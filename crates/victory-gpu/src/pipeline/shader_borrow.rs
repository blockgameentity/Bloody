//! `VICTORY_SHADER_BORROW` (runtime, default on, `=0` = copied, no warm; part of `VICTORY_HOST_SLIM`): a container the title passes in a
//! stream pipeline is read from the kept file of unpacked containers ([`super::native_unpacked`]) where it holds the
//! same bytes, instead of from a copy on our heap that is never let go.
//!
//! The file's pages are clean: the kernel drops the ones nobody reads. Same bytes = same XXH3-128 and same length, what
//! `super::shader` already tells containers apart by. The index is made while the boot prefetch reads the whole file;
//! before it is done, or for a container the file does not hold, the copy is made as before.
//! The owned and borrowed bytes are counted with the switch off too.

use rustc_hash::FxHashMap;
use std::borrow::Cow;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use victory_core::hash::{Hash, hash};

#[derive(Default)]
pub(super) struct Kept(FxHashMap<u128, &'static [u8]>);

impl Kept {
    pub(super) fn add(&mut self, bytes: &'static [u8]) {
        self.0.insert(hash(bytes).as_u128(), bytes);
    }

    /// The container whose hash starts with these 16 hex digits.
    fn find_hex(&self, hash16: &str) -> Option<&'static [u8]> {
        if hash16.len() != 16 {
            return None;
        }
        let want = u64::from_str_radix(hash16, 16).ok()?;
        self.0.iter().find(|(k, _)| (**k >> 64) as u64 == want).map(|(_, b)| *b)
    }

    fn find(&self, identity: Hash, len: usize) -> Option<&'static [u8]> {
        self.0.get(&identity.as_u128()).copied().filter(|b| b.len() == len)
    }
}

static KEPT: OnceLock<Kept> = OnceLock::new();
/// Containers and bytes: owned, borrowed.
static TALLY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Containers asked for by hash: not in the index, found.
static AS_HEX: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// An index to fill, while the switch is on and there is none yet.
pub(super) fn index_wanted() -> Option<Kept> {
    (KEPT.get().is_none() && victory_core::slim::wanted("VICTORY_SHADER_BORROW")).then(Kept::default)
}

/// [`Kept::find_hex`] in the published index; `None` too while there is none.
pub(super) fn kept_as(hash16: &str) -> Option<&'static [u8]> {
    let found = KEPT.get()?.find_hex(hash16);
    AS_HEX[usize::from(found.is_some())].fetch_add(1, Relaxed);
    found
}

pub(super) fn publish(kept: Kept) {
    let _ = KEPT.set(kept);
}

/// The bytes a shader keeps for the title's `bytes`.
pub(super) fn keep(identity: Hash, bytes: &[u8]) -> Cow<'static, [u8]> {
    keep_in(KEPT.get(), identity, bytes)
}

fn keep_in(kept: Option<&Kept>, identity: Hash, bytes: &[u8]) -> Cow<'static, [u8]> {
    let found = kept.and_then(|k| k.find(identity, bytes.len()));
    let at = 2 * usize::from(found.is_some());
    TALLY[at].fetch_add(1, Relaxed);
    TALLY[at + 1].fetch_add(bytes.len() as u64, Relaxed);
    found.map_or_else(|| Cow::Owned(bytes.to_vec()), Cow::Borrowed)
}

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    for (name, n) in ["owned", "owned_bytes", "borrowed", "borrowed_bytes"].into_iter().zip(&TALLY) {
        out.push((format!("shader_bytes.{name}"), n.load(Relaxed)));
    }
    for (name, n) in ["twin_missed", "twin_found"].into_iter().zip(&AS_HEX) {
        out.push((format!("shader_bytes.{name}"), n.load(Relaxed)));
    }
    out.push(("shader_bytes.index".to_owned(), KEPT.get().map_or(0, |k| k.0.len() as u64)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_container_the_file_holds_is_borrowed() {
        static FILE: [&[u8]; 3] = [b"DXBC one", b"DXBC two", b"DXBC three"];
        let mut kept = Kept::default();
        FILE.iter().for_each(|b| kept.add(b));
        for b in FILE {
            let title = b.to_vec();
            let got = keep_in(Some(&kept), hash(&title), &title);
            assert!(matches!(got, Cow::Borrowed(p) if p.as_ptr() == b.as_ptr() && p == title));
            assert!(matches!(keep_in(None, hash(&title), &title), Cow::Owned(v) if v == title), "no index yet");
        }
        for b in FILE {
            let hex = &hash(b).to_hex()[..16];
            assert_eq!(kept.find_hex(hex).map(<[u8]>::as_ptr), Some(b.as_ptr()), "what a scan of the file finds");
            assert!(kept.find_hex(&hex[..15]).is_none() && Kept::default().find_hex(hex).is_none());
        }
        assert!(kept.find_hex(&hash(b"DXBC four").to_hex()[..16]).is_none());
        let other = b"DXBC four".to_vec();
        assert!(matches!(keep_in(Some(&kept), hash(&other), &other), Cow::Owned(v) if v == other));
        assert!(matches!(keep_in(Some(&kept), hash(FILE[0]), b"DXBC"), Cow::Owned(_)), "another length");
        assert_eq!(TALLY.each_ref().map(|t| t.load(Relaxed)), [5, 26 + 9 + 4, 3, 26]);
    }
}
