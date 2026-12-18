//! Pure decoding of one executable's statistics (no Vulkan types, so it is
//! testable on its own): which driver counter is a register count, a local
//! memory size or a stack, and which stages an executable runs.
//!
//! Driver names differ (NVIDIA: `Register Count`, `Local Memory Size`; RADV:
//! `VGPRs`, `Spilled VGPRs`, `Scratch size`); register classes, spills and
//! memory units are kept apart and never summed.

use std::fmt;

/// NVIDIA's `Local Memory Size` carries this offset even when nothing spilled
/// (`68719476736` = 2^36 = zero bytes); the bytes are the part above it.
pub const NVIDIA_LOCAL_BIAS: u64 = 1 << 36;

/// One statistic's value, as its `format` named it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    /// A format this code does not know.
    Unknown,
}

impl Value {
    /// The value as a count, if it is a non-negative integer.
    pub fn count(self) -> Option<u64> {
        match self {
            Value::Uint(v) => Some(v),
            Value::Int(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Bool(v) => write!(f, "{v}"),
            Value::Int(v) => write!(f, "{v}"),
            Value::Uint(v) => write!(f, "{v}"),
            Value::Float(v) => write!(f, "{v:.2}"),
            Value::Unknown => f.write_str("?"),
        }
    }
}

/// The local-memory bytes behind a raw `Local Memory Size`: the NVIDIA offset
/// removed when present, any other value taken as it is.
pub fn local_bytes(raw: u64) -> u64 {
    raw.checked_sub(NVIDIA_LOCAL_BIAS).unwrap_or(raw)
}

/// What an executable's counters say, each field only when the driver gave it.
/// A local or scratch allocation alone is not proof of a spill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// NVIDIA `Register Count`.
    pub regs: Option<u64>,
    pub vgprs: Option<u64>,
    pub sgprs: Option<u64>,
    pub spilled_vgprs: Option<u64>,
    pub spilled_sgprs: Option<u64>,
    /// Code bytes.
    pub binary: Option<u64>,
    /// Call-stack bytes per thread: non-zero when the code calls a function
    /// that was not inlined.
    pub stack: Option<u64>,
    /// Local memory bytes, offset removed.
    pub local: Option<u64>,
    pub scratch: Option<u64>,
    pub shared: Option<u64>,
}

fn peak(slot: &mut Option<u64>, v: u64) {
    *slot = Some(slot.map_or(v, |old| old.max(v)));
}

impl Counters {
    /// Reads `(name, value)` pairs; names match without regard to case, a
    /// repeated name keeps its largest value, unknown names are ignored.
    pub fn from_stats<'a, I>(stats: I) -> Self
    where
        I: IntoIterator<Item = (&'a str, Value)>,
    {
        let mut c = Self::default();
        for (key, value) in stats {
            let Some(v) = value.count() else { continue };
            let key = key.trim();
            let is = |names: &[&str]| names.iter().any(|n| key.eq_ignore_ascii_case(n));
            if is(&["Register Count"]) {
                peak(&mut c.regs, v);
            } else if is(&["VGPRs", "VGPR count"]) {
                peak(&mut c.vgprs, v);
            } else if is(&["SGPRs", "SGPR count"]) {
                peak(&mut c.sgprs, v);
            } else if is(&["Spilled VGPRs"]) {
                peak(&mut c.spilled_vgprs, v);
            } else if is(&["Spilled SGPRs"]) {
                peak(&mut c.spilled_sgprs, v);
            } else if is(&["Binary Size", "Code size"]) {
                peak(&mut c.binary, v);
            } else if is(&["Stack Size"]) {
                peak(&mut c.stack, v);
            } else if is(&["Local Memory Size"]) {
                peak(&mut c.local, local_bytes(v));
            } else if is(&["Scratch size"]) {
                peak(&mut c.scratch, v);
            } else if is(&["Shared Memory Size", "LDS size"]) {
                peak(&mut c.shared, v);
            }
        }
        c
    }
}

/// `VkShaderStageFlagBits`, in bit order.
const STAGES: [(u32, &str); 14] = [
    (0x1, "VERTEX"),
    (0x2, "TESS_CONTROL"),
    (0x4, "TESS_EVAL"),
    (0x8, "GEOMETRY"),
    (0x10, "FRAGMENT"),
    (0x20, "COMPUTE"),
    (0x40, "TASK"),
    (0x80, "MESH"),
    (0x100, "RAYGEN"),
    (0x200, "ANY_HIT"),
    (0x400, "CLOSEST_HIT"),
    (0x800, "MISS"),
    (0x1000, "INTERSECTION"),
    (0x2000, "CALLABLE"),
];

/// The stages an executable runs, `+`-joined in bit order (`VERTEX+FRAGMENT`);
/// bits this table lacks follow as one hex number.
/// This is the exact attribution of an executable to its stage; the
/// executable's name (`CS`, `FS`, ...) is the driver's own label.
pub fn stage_names(bits: u32) -> String {
    let mut out = String::new();
    let mut rest = bits;
    for (bit, name) in STAGES {
        if bits & bit != 0 {
            if !out.is_empty() {
                out.push('+');
            }
            out.push_str(name);
            rest &= !bit;
        }
    }
    if rest != 0 {
        if !out.is_empty() {
            out.push('+');
        }
        out.push_str(&format!("{rest:#x}"));
    }
    if out.is_empty() {
        out.push_str("none");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(pairs: &[(&str, Value)]) -> Counters {
        Counters::from_stats(pairs.iter().copied())
    }

    #[test]
    fn nvidia_line_from_a_real_run() {
        // `compute:bcf8b3f1...(alphaResolve:CS_A_Wrapped)` in sass_board's fixture.
        let c = read(&[
            ("Register Count", Value::Uint(36)),
            ("Binary Size", Value::Uint(5248)),
            ("Stack Size", Value::Uint(0)),
            ("Local Memory Size", Value::Uint(68719476736)),
            ("Shared Memory Size", Value::Uint(16)),
        ]);
        assert_eq!(
            (c.regs, c.binary, c.stack, c.local, c.shared),
            (Some(36), Some(5248), Some(0), Some(0), Some(16))
        );
        assert_eq!((c.vgprs, c.sgprs, c.scratch), (None, None, None));
    }

    #[test]
    fn local_bias_is_removed_only_when_present() {
        assert_eq!(local_bytes(NVIDIA_LOCAL_BIAS), 0);
        assert_eq!(local_bytes(NVIDIA_LOCAL_BIAS + 64), 64);
        assert_eq!(local_bytes(NVIDIA_LOCAL_BIAS - 1), NVIDIA_LOCAL_BIAS - 1);
        assert_eq!(local_bytes(0), 0);
        assert_eq!(local_bytes(u64::MAX), u64::MAX - NVIDIA_LOCAL_BIAS);
    }

    #[test]
    fn radv_names_and_case() {
        let c = read(&[
            ("vgprs", Value::Uint(64)),
            ("SGPRs", Value::Int(8)),
            ("Spilled VGPRs", Value::Uint(2)),
            ("Scratch Size", Value::Uint(128)), // the other spelling reads the same
            ("Scratch size", Value::Uint(64)),
            ("LDS size", Value::Uint(4096)),
            ("Code size", Value::Uint(900)),
        ]);
        assert_eq!(
            (c.vgprs, c.sgprs, c.spilled_vgprs),
            (Some(64), Some(8), Some(2))
        );
        assert_eq!(
            (c.scratch, c.shared, c.binary),
            (Some(128), Some(4096), Some(900))
        );
        assert_eq!(c.local, None);
    }

    #[test]
    fn non_counts_and_unknown_names_are_ignored() {
        let c = read(&[
            ("Register Count", Value::Float(36.0)),
            ("Binary Size", Value::Int(-1)),
            ("Stack Size", Value::Bool(true)),
            ("Local Memory Size", Value::Unknown),
            ("Max Waves", Value::Uint(12)),
        ]);
        assert_eq!(c, Counters::default());
    }

    #[test]
    fn repeats_keep_the_peak_after_decoding() {
        let c = read(&[
            ("Local Memory Size", Value::Uint(NVIDIA_LOCAL_BIAS + 96)),
            ("Local Memory Size", Value::Uint(NVIDIA_LOCAL_BIAS)),
            ("Register Count", Value::Uint(40)),
            ("Register Count", Value::Uint(32)),
        ]);
        assert_eq!((c.local, c.regs), (Some(96), Some(40)));
    }

    #[test]
    fn stages_name_the_executable() {
        assert_eq!(stage_names(0x20), "COMPUTE");
        assert_eq!(stage_names(0x10), "FRAGMENT");
        assert_eq!(stage_names(0x80), "MESH");
        assert_eq!(stage_names(0x1 | 0x10), "VERTEX+FRAGMENT");
        assert_eq!(stage_names(0), "none");
        assert_eq!(stage_names(0x20 | 0x4000_0000), "COMPUTE+0x40000000");
    }

    #[test]
    fn values_print_as_before() {
        assert_eq!(Value::Bool(true).to_string(), "true");
        assert_eq!(Value::Int(-3).to_string(), "-3");
        assert_eq!(Value::Uint(7).to_string(), "7");
        assert_eq!(Value::Float(1.0).to_string(), "1.00");
        assert_eq!(Value::Unknown.to_string(), "?");
    }
}
