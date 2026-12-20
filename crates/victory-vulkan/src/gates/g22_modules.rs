//! G22's module picker: real translated compute modules out of the SPIR-V cache, spread over the size range,
//! so the gate switches between many distinct pipelines (the live tail has 1,200+) and not between five.

use std::path::Path;

use super::g14_spv::{archived_spirv, cache_dir, load_real};

/// The `GLCompute` execution model of an `OpEntryPoint`.
const GL_COMPUTE: u32 = 5;
const OP_ENTRY_POINT: u32 = 15;

/// Whether the first entry point of `module` is a compute one.
pub(super) fn is_compute(module: &[u8]) -> bool {
    let w = |i: usize| module.get(i * 4..i * 4 + 4).map(|c| u32::from_le_bytes(c.try_into().unwrap()));
    let (mut at, words) = (5usize, module.len() / 4);
    while at < words {
        let Some(head) = w(at) else { return false };
        let (op, count) = (head & 0xffff, (head >> 16) as usize);
        if count == 0 {
            return false;
        }
        if op == OP_ENTRY_POINT {
            return w(at + 1) == Some(GL_COMPUTE);
        }
        at += count;
    }
    false
}

/// `want` items spread evenly over `sorted` (first and last included when `want >= 2`).
pub(super) fn spaced<T>(sorted: &[T], want: usize) -> Vec<&T> {
    match (sorted.len(), want) {
        (_, 0) | (0, _) => Vec::new(),
        (n, w) if w >= n => sorted.iter().collect(),
        (_, 1) => vec![&sorted[sorted.len() / 2]],
        (n, w) => (0..w).map(|i| &sorted[i * (n - 1) / (w - 1)]).collect(),
    }
}

/// A cache entry's module, or why not.
fn read_entry(path: &Path) -> Result<Vec<u8>, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let raw = zstd::decode_all(bytes.as_slice()).map_err(|e| e.to_string())?;
    archived_spirv(&raw).map(<[u8]>::to_vec)
}

/// `(hash, module)` of the named hashes (those found), then up to `auto` more compute modules of at most
/// `max_bytes` from the cache directory, spread over their sizes. At most `scan` cache files are read.
pub(super) fn pick(named: &[&str], auto: usize, max_bytes: usize, scan: usize) -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = named.iter().filter_map(|h| load_real(h).ok().map(|(m, _)| ((*h).to_owned(), m))).collect();
    if auto == 0 {
        return out;
    }
    let mut found: Vec<(usize, String, Vec<u8>)> = Vec::new();
    let mut dirs: Vec<_> = std::fs::read_dir(cache_dir()).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    let mut read = 0usize;
    'scan: for d in dirs {
        let mut files: Vec<_> = std::fs::read_dir(&d).into_iter().flatten().flatten().map(|e| e.path()).collect();
        files.sort();
        for f in files {
            let Some(hash) = f.file_stem().and_then(|s| s.to_str()).filter(|_| f.extension().is_some_and(|e| e == "zst")) else { continue };
            if out.iter().any(|(h, _)| h == hash) {
                continue;
            }
            if read >= scan {
                break 'scan;
            }
            read += 1;
            if let Ok(m) = read_entry(&f)
                && m.len() <= max_bytes
                && is_compute(&m)
            {
                found.push((m.len(), hash.to_owned(), m));
            }
        }
    }
    found.sort_by_key(|(len, h, _)| (*len, h.clone()));
    let picks: Vec<String> = spaced(&found, auto).into_iter().map(|(_, h, _)| h.clone()).collect();
    for (_, h, m) in found {
        if picks.contains(&h) {
            out.push((h, m));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module(model: u32) -> Vec<u8> {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        w.extend([(3 << 16) | 17, 1, 0]); // OpCapability
        w.extend([(3 << 16) | OP_ENTRY_POINT, model, 7]);
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn the_first_entry_points_execution_model_decides() {
        assert!(is_compute(&module(GL_COMPUTE)));
        assert!(!is_compute(&module(0)), "a vertex module is not compute");
        assert!(!is_compute(&module(4)), "a fragment module is not compute");
        assert!(!is_compute(&[1, 2, 3]));
        assert!(!is_compute(&[]));
    }

    #[test]
    fn spaced_spreads_over_the_sorted_list() {
        let v: Vec<u32> = (0..101).collect();
        assert_eq!(spaced(&v, 5).into_iter().copied().collect::<Vec<_>>(), [0, 25, 50, 75, 100]);
        assert_eq!(spaced(&v, 1).into_iter().copied().collect::<Vec<_>>(), [50]);
        assert_eq!(spaced(&v, 500).len(), 101);
        assert!(spaced(&v, 0).is_empty() && spaced::<u32>(&[], 3).is_empty());
        let one = [7u32];
        assert_eq!(spaced(&one, 2).len(), 1);
    }
}
