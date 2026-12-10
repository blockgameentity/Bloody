//! Dense indices for literal S# (`VICTORY_SAMPLER_STATE=1`), per process.
//!
//! A shader that builds its S# from constants names its sampler through a
//! specialization constant (`crate::sampler_spec`), so two S# can never share
//! a bucket the way two hashes can. This registry hands out the value of each
//! constant at pipeline creation and the host writes the sampler to the same
//! index; nothing is stored, so a translation, a shader cache entry or a
//! pipeline library carries no number that another process could assign
//! differently (the pipeline binary key includes the values).

use parking_lot::Mutex;
use std::collections::HashMap;

/// Most dense entries (the host makes at most 1,500 samplers).
pub const MAX_DENSE: u32 = 1024;

static MAP: Mutex<Option<HashMap<[u32; 4], u32>>> = Mutex::new(None);

/// The process's dense index of canonical S# `w` (assigned on first ask);
/// `None` once [`MAX_DENSE`] are used.
pub fn dense(w: [u32; 4]) -> Option<u32> {
    let mut g = MAP.lock();
    let m = g.get_or_insert_with(HashMap::new);
    if let Some(n) = m.get(&w) {
        return Some(*n);
    }
    let n = m.len() as u32;
    (n < MAX_DENSE).then(|| {
        m.insert(w, n);
        n
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices_are_dense_and_stable_within_a_process() {
        assert_eq!(dense([1, 2, 3, 4]), Some(0));
        assert_eq!(dense([5, 6, 7, 8]), Some(1));
        assert_eq!(dense([1, 2, 3, 4]), Some(0));
        for k in 2..MAX_DENSE {
            assert_eq!(dense([k + 100, 0, 0, 0]), Some(k));
        }
        assert_eq!(dense([9, 9, 9, 9]), None);
        assert_eq!(dense([5, 6, 7, 8]), Some(1));
    }
}
