//! One-off parameter slices for the compute mesh fallback (`crate::mesh_fallback`).

use super::{device_words, snapshot_constants, which, with_tables};

/// A fresh graphics-ring slice holding `list`'s current graphics root arguments
/// with `extra` slots overwritten (the scratch addresses of one mesh draw), or
/// `None` when the list has no entry. It is not remembered as the list's
/// offset: the next ordinary draw binds the list's own slice again.
pub(crate) fn publish_with(list: crate::list::This, extra: &[(u32, u64)]) -> Option<u32> {
    let w = which(false);
    let (roots, consts) = with_tables(|t| {
        let entry = t.lists.get(&(list as usize))?;
        let roots = entry.roots[w];
        let consts = snapshot_constants(&entry.constants[w], &roots);
        Some((roots, consts))
    })?;
    let (words, _) = device_words(&roots, &consts, None);
    let mut words: Vec<(u32, u64)> = words.into_iter().filter(|(s, _)| !extra.iter().any(|(e, _)| e == s)).collect();
    words.extend_from_slice(extra);
    let at = victory_vulkan::pipeline::write_parameters(&words);
    super::carry::note(list as usize, at);
    Some(at)
}
