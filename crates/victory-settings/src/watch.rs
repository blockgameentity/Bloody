//! Lightweight mtime + byte-comparison watcher for live `victory.toml` edits
//! that ignores saves written by [`SettingsStore`] itself.

use std::time::{Duration, Instant, SystemTime};

use anyhow::Result;

use crate::store::SettingsStore;

/// Polls `victory.toml` mtime at a bounded cadence and reloads only when the
/// file bytes differ from the store's own last write.
pub struct FileWatcher {
    interval: Duration,
    last_check: Option<Instant>,
    last_mtime: Option<SystemTime>,
    last_bytes: Vec<u8>,
}

impl FileWatcher {
    /// Creates a watcher seeded with `store`'s initial file state.
    pub fn new(store: &SettingsStore, interval: Duration) -> Self {
        let last_mtime = std::fs::metadata(store.path())
            .and_then(|m| m.modified())
            .ok();
        Self {
            interval,
            last_check: None,
            last_mtime,
            last_bytes: store.last_written_bytes(),
        }
    }

    /// Checks for external changes if `interval` has elapsed since the previous poll.
    /// Returns `Ok(true)` when a change from outside this process was reloaded.
    pub fn poll(&mut self, store: &SettingsStore, now: Instant) -> Result<bool> {
        if let Some(prev) = self.last_check
            && now.saturating_duration_since(prev) < self.interval
        {
            return Ok(false);
        }
        self.last_check = Some(now);

        let mtime = match std::fs::metadata(store.path()).and_then(|m| m.modified()) {
            Ok(m) => Some(m),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        if mtime == self.last_mtime {
            return Ok(false);
        }
        self.last_mtime = mtime;

        let current_bytes = match std::fs::read(store.path()) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        // Ignore our own saves (mtime bumped by `SettingsStore::set_value` / `clear_pending`).
        let self_bytes = store.last_written_bytes();
        if current_bytes == self_bytes || current_bytes == self.last_bytes {
            self.last_bytes = current_bytes;
            return Ok(false);
        }

        self.last_bytes = current_bytes;
        store.reload()?;
        Ok(true)
    }
}
