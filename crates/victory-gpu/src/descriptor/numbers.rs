//! From a value to its number in an append-only or reused list (`VICTORY_VIEW_NUMBERS`, default on, `=0` = the map; runtime, no warm).
//!
//! The views table kept every shape and every entry twice: in its list and again as the key of a hash map. A placed
//! shape is 116 bytes and the title makes new ones all the time (4,194,304 after half an hour, `ownerless_cap`): the
//! map alone is then ~970 MiB. Here the index holds a 32-bit hash and the number, 9 bytes a bucket; a look-up compares
//! the value in the list itself, so an answer is the map's answer. Growing re-reads no value.

use hashbrown::HashTable;
use rustc_hash::FxHashMap;
use std::hash::{Hash, Hasher};

pub(super) enum Numbers<T> {
    /// As before: the value is the key.
    Map(FxHashMap<T, u32>),
    /// The value's hash and its number.
    Slim(HashTable<(u32, u32)>),
}

fn short<T: Hash>(value: &T) -> u32 {
    let mut h = rustc_hash::FxHasher::default();
    value.hash(&mut h);
    (h.finish().wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as u32
}

/// The table's 64 bits from the 32 kept (it takes its tag from the high bits, its bucket from the low ones).
fn spread(short: u32) -> u64 {
    u64::from(short).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

impl<T: Hash + Eq + Clone> Numbers<T> {
    pub(super) fn new(slim: bool) -> Self {
        if slim { Self::Slim(HashTable::new()) } else { Self::Map(FxHashMap::default()) }
    }

    /// The number of `value`; `at` reads the list the numbers point into.
    #[inline]
    pub(super) fn get<'a>(&self, value: &T, at: impl Fn(u32) -> &'a T) -> Option<u32>
    where
        T: 'a,
    {
        match self {
            Self::Map(m) => m.get(value).copied(),
            Self::Slim(t) => {
                let s = short(value);
                t.find(spread(s), |&(h, n)| h == s && at(n) == value).map(|&(_, n)| n)
            }
        }
    }

    /// Adds `value`, which is not there yet.
    pub(super) fn insert(&mut self, value: &T, n: u32) {
        match self {
            Self::Map(m) => {
                m.insert(value.clone(), n);
            }
            Self::Slim(t) => {
                let s = short(value);
                t.insert_unique(spread(s), (s, n), |&(h, _)| spread(h));
            }
        }
    }

    /// Drops `value` if it is there under `n`; whether it was. `value` is what the list holds at `n`: with another
    /// value's number and an equal hash the slim form would drop that one.
    pub(super) fn remove(&mut self, value: &T, n: u32) -> bool {
        match self {
            Self::Map(m) => m.get(value) == Some(&n) && m.remove(value).is_some(),
            // (A number is in the table at most once, under the hash of the value it stands for.)
            Self::Slim(t) => {
                let s = short(value);
                t.find_entry(spread(s), |&e| e == (s, n)).map(|e| e.remove()).is_ok()
            }
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Map(m) => m.len(),
            Self::Slim(t) => t.len(),
        }
    }

    /// Bytes held (buckets are powers of two, an eighth of them empty).
    pub(super) fn bytes(&self) -> usize {
        let (capacity, entry) = match self {
            Self::Map(m) => (m.capacity(), size_of::<(T, u32)>()),
            Self::Slim(t) => (t.capacity(), size_of::<(u32, u32)>()),
        };
        if capacity == 0 { 0 } else { (capacity + capacity / 7).next_power_of_two() * (entry + 1) }
    }
}

/// Whether the views table is made with the slim index.
pub(super) fn slim() -> bool {
    victory_core::slim::wanted("VICTORY_VIEW_NUMBERS")
}

#[cfg(test)]
#[path = "numbers_tests.rs"]
mod tests;
