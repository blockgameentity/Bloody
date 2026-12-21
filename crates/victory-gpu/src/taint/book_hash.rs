//! The hasher of the book's maps (`VICTORY_CH_BOOK_FX`, default on, `=0` = SipHash as before). The maps are keyed by a list's address
//! or a 16-character shader hash and probed once or twice per dispatch under the book lock: SipHash 1-3 was ~20-25 ns of each probe.
//! The keys come from the title and from us, never from an attacker; a map's answers do not depend on its hasher.

use std::hash::{BuildHasher, Hasher};

use rustc_hash::FxHasher;

/// Builds [`Either`]: Fx when the switch was on when the map was made (a map keeps its hasher: a switch flipped later must not change how its keys hash).
#[derive(Clone)]
pub(crate) struct Build {
    fx: bool,
}

impl Default for Build {
    fn default() -> Self {
        Self { fx: crate::compute_hooks::BOOK_FX.on() }
    }
}

pub(crate) enum Either {
    Fx(FxHasher),
    Sip(std::hash::DefaultHasher),
}

impl BuildHasher for Build {
    type Hasher = Either;

    #[inline]
    fn build_hasher(&self) -> Either {
        if self.fx { Either::Fx(FxHasher::default()) } else { Either::Sip(std::hash::DefaultHasher::new()) }
    }
}

impl Hasher for Either {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        match self {
            Either::Fx(h) => h.write(bytes),
            Either::Sip(h) => h.write(bytes),
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        match self {
            Either::Fx(h) => h.write_u8(i),
            Either::Sip(h) => h.write_u8(i),
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        match self {
            Either::Fx(h) => h.write_u64(i),
            Either::Sip(h) => h.write_u64(i),
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        match self {
            Either::Fx(h) => h.write_usize(i),
            Either::Sip(h) => h.write_usize(i),
        }
    }

    #[inline]
    fn finish(&self) -> u64 {
        match self {
            Either::Fx(h) => h.finish(),
            Either::Sip(h) => h.finish(),
        }
    }
}

pub(crate) type Map<K, V> = std::collections::HashMap<K, V, Build>;
pub(crate) type Set<K> = std::collections::HashSet<K, Build>;
