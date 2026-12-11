//! Which rows of a pass each pixel shader may write, from the scissor in force at its draws
//! (`pass #N: rows a..b written by <hash>(name)`): names the TL permutation that owns a band
//! of the lit target without a bisect.

use std::collections::{BTreeMap, HashMap};

use super::{PassRecord, PipelineMeta};

/// `(owner, first row, last row, draws, distinct rects)` per owner, in first-draw order.
pub(super) fn owner_rows(draws: &[(String, Option<[i32; 4]>)]) -> Vec<(String, i32, i32, usize, usize)> {
    let mut order: Vec<String> = Vec::new();
    let mut by: BTreeMap<String, (i32, i32, usize, Vec<[i32; 4]>)> = BTreeMap::new();
    for (owner, rect) in draws {
        let Some(r) = rect else { continue };
        if !by.contains_key(owner) {
            order.push(owner.clone());
        }
        let e = by.entry(owner.clone()).or_insert((i32::MAX, i32::MIN, 0, Vec::new()));
        e.0 = e.0.min(r[1]);
        e.1 = e.1.max(r[1] + r[3] - 1);
        e.2 += 1;
        if !e.3.contains(r) {
            e.3.push(*r);
        }
    }
    order
        .into_iter()
        .map(|o| {
            let (a, b, n, rects) = by.remove(&o).expect("owner present");
            (o, a, b, n, rects.len())
        })
        .collect()
}

/// The `rows:` lines of one pass (empty when no draw had a scissor).
pub(super) fn rows_lines(pass: &PassRecord, pipes: &HashMap<u64, PipelineMeta>, idx: usize) -> String {
    let draws: Vec<(String, Option<[i32; 4]>)> = pass
        .draws
        .iter()
        .map(|d| {
            let owner = pipes.get(&d.key.pipeline_raw).map_or_else(
                || "none".to_owned(),
                |m| m.label.split('+').find_map(|s| s.strip_prefix("pixel:")).unwrap_or("?").to_owned(),
            );
            (owner, d.rect)
        })
        .collect();
    let mut out = String::new();
    for (owner, a, b, n, rects) in owner_rows(&draws) {
        out.push_str(&format!("  pass #{idx}: rows {a}..{b} written by {owner} ({n} draws, {rects} distinct scissors)\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::owner_rows;

    #[test]
    fn rows_are_the_union_of_each_owners_scissors() {
        let _serial = crate::test_serial::lock();
        let d = vec![
            ("aaa(PS_A)".to_owned(), Some([0, 96, 2560, 96])),
            ("bbb(PS_B)".to_owned(), Some([0, 0, 2560, 96])),
            ("aaa(PS_A)".to_owned(), Some([0, 288, 2560, 96])),
            ("aaa(PS_A)".to_owned(), Some([0, 288, 2560, 96])),
            ("ccc(PS_C)".to_owned(), None),
        ];
        let r = owner_rows(&d);
        assert_eq!(r, vec![("aaa(PS_A)".to_owned(), 96, 383, 3, 2), ("bbb(PS_B)".to_owned(), 0, 95, 1, 1)]);
    }
}
