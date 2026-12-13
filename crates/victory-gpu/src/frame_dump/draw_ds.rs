//! The depth state each draw of a pass really ran under.
//!
//! A pass header shows the *last* depth/stencil state set inside the pass
//! (`PassRecord`), so a draw that turned the depth write off, tested with
//! another function, or ran under a viewport with another z-range was
//! invisible in the dump. Every draw now carries a tag; `lines` prints a
//! histogram per pass: `depth: T1 W1 GREATER_OR_EQUAL S1 ALWAYS z=0..1: 9e93x3 ...`.

use std::collections::{BTreeMap, HashMap};

use super::{PassRecord, PipelineMeta};

fn flag(v: Option<bool>) -> char {
    match v {
        Some(true) => '1',
        Some(false) => '0',
        None => '?',
    }
}

/// The state tag of one draw.
pub(super) fn tag(
    test: Option<bool>,
    write: Option<bool>,
    cmp: Option<&str>,
    stencil: Option<bool>,
    stencil_cmp: Option<&str>,
    vz: Option<(f32, f32)>,
) -> String {
    let z = vz.map_or_else(|| "?".to_owned(), |(a, b)| format!("{a}..{b}"));
    format!(
        "T{} W{} {} S{} {} z={z}",
        flag(test),
        flag(write),
        cmp.unwrap_or("none"),
        flag(stencil),
        stencil_cmp.unwrap_or("none"),
    )
}

/// One line per distinct tag of the pass, with the pixel programs (first four
/// hex digits) that drew under it, and `nopipe` for a draw bound to nothing.
pub(super) fn lines(pass: &PassRecord, pipes: &HashMap<u64, PipelineMeta>) -> String {
    let mut by: BTreeMap<&str, BTreeMap<String, usize>> = BTreeMap::new();
    for d in &pass.draws {
        let name = pipes.get(&d.key.pipeline_raw).map_or_else(
            || "nopipe".to_owned(),
            |m| {
                let pixel = m.label.split('+').find_map(|s| s.strip_prefix("pixel:")).unwrap_or("?");
                pixel.chars().take(4).collect()
            },
        );
        *by.entry(d.ds.as_str()).or_default().entry(name).or_default() += 1;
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
        let t = tag(Some(true), Some(false), Some("GREATER_OR_EQUAL"), Some(false), None, Some((0.0, 1.0)));
        assert_eq!(t, "T1 W0 GREATER_OR_EQUAL S0 none z=0..1");
        assert_eq!(tag(None, None, None, None, None, None), "T? W? none S? none z=?");
    }
}
