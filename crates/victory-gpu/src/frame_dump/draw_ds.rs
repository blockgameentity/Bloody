//! The depth state each draw of a pass really ran under.
//!
//! A pass header shows the *last* depth/stencil state set inside the pass
//! (`PassRecord`), so a draw that turned the depth write off, tested with
//! another function, or ran under a viewport with another z-range was
//! invisible in the dump. Every draw now carries a tag; `lines` prints a
//! histogram per pass: `depth: T1 W1 GREATER_OR_EQUAL S1 ALWAYS z=0..1: 9e93x3 ...`.

use std::collections::{BTreeMap, HashMap};

use ash::vk;

use super::{PassRecord, PipelineMeta};

fn flag(v: Option<bool>) -> char {
    match v {
        Some(true) => '1',
        Some(false) => '0',
        None => '?',
    }
}

/// `value` as the dump prints it, `none` when nothing set it.
pub(super) fn named<T: std::fmt::Debug>(value: Option<T>) -> String {
    value.map_or_else(|| "none".to_owned(), |v| format!("{v:?}"))
}

/// The state of one draw, kept as values: it is turned into text only when the
/// dump is written, not on the submit thread for every draw.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tag {
    pub(super) test: Option<bool>,
    pub(super) write: Option<bool>,
    pub(super) cmp: Option<vk::CompareOp>,
    pub(super) stencil: Option<bool>,
    pub(super) stencil_cmp: Option<vk::CompareOp>,
    pub(super) vz: Option<(f32, f32)>,
    /// The depth bias where it is on: constant, clamp, slope.
    pub(super) bias: Option<[f32; 3]>,
}

impl std::fmt::Display for Tag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "T{} W{} {} S{} {} z=",
            flag(self.test),
            flag(self.write),
            named(self.cmp),
            flag(self.stencil),
            named(self.stencil_cmp),
        )?;
        match self.vz {
            Some((a, b)) => write!(f, "{a}..{b}")?,
            None => f.write_str("?")?,
        }
        match self.bias {
            Some([constant, clamp, slope]) => write!(f, " bias={constant}/{clamp}/{slope}"),
            None => Ok(()),
        }
    }
}

/// One line per distinct tag of the pass, with the pixel programs (first four
/// hex digits) that drew under it, and `nopipe` for a draw bound to nothing.
pub(super) fn lines(pass: &PassRecord, pipes: &HashMap<u64, PipelineMeta>) -> String {
    let mut by: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    for d in &pass.draws {
        let name = pipes.get(&d.key.pipeline_raw).map_or_else(
            || "nopipe".to_owned(),
            |m| {
                let pixel = m.label.split('+').find_map(|s| s.strip_prefix("pixel:")).unwrap_or("?");
                pixel.chars().take(4).collect()
            },
        );
        *by.entry(d.ds.to_string()).or_default().entry(name).or_default() += 1;
    }
    let mut out = String::new();
    for (tag, names) in by {
        let each: Vec<String> = names.iter().map(|(n, c)| format!("{n}x{c}")).collect();
        out.push_str(&format!("  depth: {tag}: {}\n", each.join(" ")));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tag_names_test_write_compare_and_z_range() {
        let t = Tag {
            test: Some(true),
            write: Some(false),
            cmp: Some(vk::CompareOp::GREATER_OR_EQUAL),
            stencil: Some(false),
            stencil_cmp: None,
            vz: Some((0.0, 1.0)),
            bias: None,
        };
        assert_eq!(t.to_string(), "T1 W0 GREATER_OR_EQUAL S0 none z=0..1");
        let biased = Tag { bias: Some([1.0, 0.0, 1.5]), ..t };
        assert_eq!(biased.to_string(), "T1 W0 GREATER_OR_EQUAL S0 none z=0..1 bias=1/0/1.5");
        let unset = Tag { test: None, write: None, cmp: None, stencil: None, stencil_cmp: None, vz: None, bias: None };
        assert_eq!(unset.to_string(), "T? W? none S? none z=?");
    }
}
