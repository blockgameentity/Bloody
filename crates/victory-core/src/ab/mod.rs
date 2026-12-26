//! Paired A/B measurements inside one game load (`victory-soak --ab-variants` / `--ab-switches`).
//!
//! Loads differ by 10-50 % from host noise, so two loads cannot judge a 5 % change. Here one run alternates
//! between arms (translation variants of chosen shaders, or runtime switches) in short blocks in a palindrome
//! order (`A B B A`, or `0 1 2 2 1 0`), and each cycle of blocks gives one paired difference. This module is the
//! portable part: the schedule, what may be an arm, the run file the child writes ([`file`]) and the statistics
//! ([`stats`]). The device side is `victory_gpu::ab`, the report `victory-harness`'s `ab_inrun`.
//!
//! Off (no `VICTORY_AB_*` variable) nothing here runs beyond one relaxed load per switch check.

pub mod file;
pub mod live;
pub mod stats;

/// The child's variables.
pub const VARIANTS_ENV: &str = "VICTORY_AB_VARIANTS";
pub const HASHES_ENV: &str = "VICTORY_AB_VARIANT_HASHES";
pub const VARIANT_BLOCK_ENV: &str = "VICTORY_AB_VARIANT_BLOCK";
pub const SWITCHES_ENV: &str = "VICTORY_AB_SWITCHES";
pub const SWITCH_BLOCK_ENV: &str = "VICTORY_AB_SWITCH_BLOCK";
pub const SWITCH_SETTLE_ENV: &str = "VICTORY_AB_SWITCH_SETTLE";
pub const OUT_ENV: &str = "VICTORY_AB_OUT";

/// Default block lengths in frames: a shader variant flips every few (a timestamp read a frame or two late must
/// still find its cycle), a runtime
/// switch changes CPU caches and queues, so its blocks are long and their first frames are not measured.
pub const VARIANT_BLOCK: u64 = 4;
pub const SWITCH_BLOCK: u64 = 60;
pub const SWITCH_SETTLE: u64 = 5;

/// One arm's variables (the base arm, 0, is empty: the run's own environment).
pub type Arm = Vec<(String, String)>;

/// Which arm a frame runs, for `arms` arms including the base: blocks of `block` frames in the palindrome
/// `0 1 .. n-1 n-1 .. 1 0` (`A B B A` for two), so a linear drift of the scene cancels inside a cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Schedule {
    pub arms: u64,
    pub block: u64,
}

impl Schedule {
    pub fn new(arms: usize, block: u64) -> Self {
        Self { arms: (arms as u64).max(1), block: block.max(1) }
    }

    /// Frames of one cycle (every arm twice).
    pub fn cycle_frames(&self) -> u64 {
        self.block * self.arms * 2
    }

    pub fn cycle(&self, frame: u64) -> u64 {
        frame / self.cycle_frames()
    }

    /// The block number of `frame` (across cycles).
    pub fn block_of(&self, frame: u64) -> u64 {
        frame / self.block
    }

    pub fn arm(&self, frame: u64) -> usize {
        let at = self.block_of(frame) % (self.arms * 2);
        (if at < self.arms { at } else { self.arms * 2 - 1 - at }) as usize
    }
}

/// `VAR=v;VAR=v|VAR=v` (the child's form of the arms after the base).
pub fn parse_arms(spec: &str) -> Result<Vec<Arm>, String> {
    spec.split('|')
        .map(str::trim)
        .filter(|side| !side.is_empty())
        .map(|side| {
            side.split(';')
                .map(str::trim)
                .filter(|pair| !pair.is_empty())
                .map(|pair| {
                    pair.split_once('=')
                        .filter(|(k, _)| k.starts_with("VICTORY_"))
                        .map(|(k, v)| (k.to_owned(), v.to_owned()))
                        .ok_or_else(|| format!("`{pair}` is not VICTORY_NAME=value"))
                })
                .collect()
        })
        .collect()
}

pub fn format_arms(arms: &[Arm]) -> String {
    arms.iter().map(|a| format_arm(a)).collect::<Vec<_>>().join("|")
}

/// `VAR=v;VAR=v`, or `base` for the empty arm.
pub fn format_arm(arm: &[(String, String)]) -> String {
    if arm.is_empty() {
        return "base".to_owned();
    }
    arm.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(";")
}

/// Keyed switches that may not be a variant arm: the runtime does something different for them too (a table
/// it publishes, a layout, a device feature in the folder name), so swapping only the module would measure a
/// broken pipeline. `*` = prefix.
const RUNTIME_COUPLED: &[&str] = &[
    "VICTORY_PTR_CHECK", "VICTORY_PTR_PAGEDIR", "VICTORY_PTR_COUNT", "VICTORY_DESC_HEAP", "VICTORY_DESC_HEAP_GFX",
    "VICTORY_MESH_*", "VICTORY_SPV_FEATURES", "VICTORY_MAX_RECONV", "VICTORY_QUAD_CONTROL", "VICTORY_COMPUTE_DERIV",
    "VICTORY_FLOAT_CONTROLS", "VICTORY_F16", "VICTORY_INTERLOCK", "VICTORY_BVH_*", "VICTORY_BINARY_SHADERS",
    "VICTORY_HOST_RDNA", "VICTORY_VIEW_LIMIT", "VICTORY_VIEW_HEAP_LIMIT", "VICTORY_SAMPLED_MARKS",
    "VICTORY_VK_MEMORY_MODEL", "VICTORY_SAMPLED_ARRAYS",
    "VICTORY_DEVMEM_BITMAP", "VICTORY_SAMPLER_HEAP", "VICTORY_TEX_FEEDBACK", "VICTORY_LOOP_LIMIT_COUNT", "VICTORY_SLICE_STAMP",
    "VICTORY_FRAGMENT_*", "VICTORY_VERTEX_*",
    // The title draws at that size; only the TAA resolve's module follows it.
    "VICTORY_OUTPUT",
];

fn coupled(name: &str) -> bool {
    RUNTIME_COUPLED.iter().any(|p| match p.strip_suffix('*') {
        Some(prefix) => name.starts_with(prefix),
        None => name == *p,
    })
}

/// Refuses variant arms that would not measure what they say. `keyed` = the translator's keyed switches
/// (`victory_shaders::fast_cache::key_vars`): only those give an arm a SPIR-V folder of its own.
pub fn check_variants(arms: &[Arm], keyed: &[&str]) -> Result<(), String> {
    if arms.is_empty() {
        return Err("no variant arm".to_owned());
    }
    for (name, _) in arms.iter().flatten() {
        if coupled(name) {
            return Err(format!("{name}: the runtime changes with it too, so a swapped module would not be that run (warm and --ab-live it instead)"));
        }
        if !keyed.contains(&name.as_str()) {
            return Err(format!("{name}: not a keyed translator switch, so its module is the base's (a runtime switch belongs in --ab-switches)"));
        }
    }
    if let Some(empty) = arms.iter().position(|a| a.is_empty()) {
        return Err(format!("variant arm {} sets nothing", empty + 1));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arm(pairs: &[(&str, &str)]) -> Arm {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn two_arms_run_abba_and_every_arm_gets_the_same_frames() {
        let s = Schedule::new(2, 1);
        assert_eq!((0..8).map(|f| s.arm(f)).collect::<Vec<_>>(), [0, 1, 1, 0, 0, 1, 1, 0]);
        for (arms, block) in [(2, 1), (2, 3), (3, 1), (5, 60)] {
            let s = Schedule::new(arms, block);
            let mut count = vec![0u64; arms];
            let mut middle = vec![0u64; arms];
            for f in 0..s.cycle_frames() {
                count[s.arm(f)] += 1;
                middle[s.arm(f)] += f;
            }
            assert!(count.iter().all(|&c| c == 2 * block), "{arms} {block} {count:?}");
            // The palindrome: every arm's frames have the same mean time, so a linear drift cancels.
            assert!(middle.windows(2).all(|w| w[0] == w[1]), "{middle:?}");
        }
        assert_eq!(s.cycle(3), 0);
        assert_eq!(s.cycle(4), 1);
    }

    #[test]
    fn arms_round_trip() {
        let arms = vec![arm(&[("VICTORY_A", "1"), ("VICTORY_B", "0")]), arm(&[("VICTORY_C", "")])];
        assert_eq!(parse_arms(&format_arms(&arms)).unwrap(), arms);
        assert!(parse_arms("PATH=1").is_err());
        assert!(parse_arms("VICTORY_A").is_err());
    }

    #[test]
    fn variants_that_the_runtime_shares_or_that_are_not_keyed_are_refused() {
        let keyed = ["VICTORY_GVN_ROOT", "VICTORY_PTR_CHECK", "VICTORY_MESH_CULL"];
        assert!(check_variants(&[arm(&[("VICTORY_GVN_ROOT", "0")])], &keyed).is_ok());
        for bad in ["VICTORY_PTR_CHECK", "VICTORY_MESH_CULL", "VICTORY_STAMP_PREFETCH"] {
            let e = check_variants(&[arm(&[(bad, "0")])], &keyed).unwrap_err();
            assert!(e.starts_with(bad), "{e}");
        }
        assert!(check_variants(&[], &keyed).is_err());
        assert!(check_variants(&[Vec::new()], &keyed).is_err());
    }
}
