//! Thread-safe store owning the lock-free `ArcSwap<Settings>` snapshot,
//! `victory.toml` writes, and startup crash-revert (`pending`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use arc_swap::ArcSwap;
use parking_lot::Mutex;

use crate::persistence::{
    SettingsEdit, default_settings_path, read_settings_file, write_settings_edit,
};
use crate::registry::{Apply, Capabilities, REGISTRY, Settings, meta_for, resolve_all};

/// Startup toast surfaced when the previous run crashed before clearing `pending`.
pub const START_REVERTED_TOAST: &str = "Settings reverted: the last start crashed";

type EnvFn = Box<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Owns the live `ArcSwap<Settings>` snapshot and serializes edits to `victory.toml`.
pub struct SettingsStore {
    path: PathBuf,
    caps: Capabilities,
    env: EnvFn,
    snapshot: ArcSwap<Settings>,
    write_lock: Mutex<()>,
    last_written_bytes: Mutex<Vec<u8>>,
}

impl SettingsStore {
    /// Opens the store at `<data_dir>/victory.toml` against process environment variables.
    pub fn open_default(caps: Capabilities) -> Result<Self> {
        let path = default_settings_path()?;
        Self::open_with_env(
            path,
            caps,
            Box::new(|k| std::env::var(k).ok()),
        )
    }

    /// Opens the store at `path` using a custom env lookup (for unit tests).
    pub fn open_with_env(
        path: PathBuf,
        caps: Capabilities,
        env: EnvFn,
    ) -> Result<Self> {
        let mut parsed = read_settings_file(&path)?;
        let mut startup_toast = None;
        let mut last_written = parsed.raw_bytes.clone();

        // Crash-revert: if a prior launch died before presenting its first frame,
        // `pending` is still present -> revert that key and surface a toast.
        if let Some(reverted_key) = parsed.pending.take() {
            let mut edit = SettingsEdit {
                pending: Some(None),
                pending_previous: Some(None),
                ..Default::default()
            };
            if let Some(prev) = parsed.pending_previous.take() {
                parsed.values.insert(reverted_key.clone(), prev.clone());
                edit.updates.insert(reverted_key.clone(), Some(prev));
            } else {
                parsed.values.remove(&reverted_key);
                edit.updates.insert(reverted_key.clone(), None);
            }
            last_written = write_settings_edit(&path, &edit)?;
            startup_toast = Some(format!("{START_REVERTED_TOAST} ({reverted_key})"));
            tracing::warn!(key = %reverted_key, "{START_REVERTED_TOAST}");
        }

        let initial = resolve_all(&parsed.values, &*env, &caps, None, startup_toast);
        Ok(Self {
            path,
            caps,
            env,
            snapshot: ArcSwap::from_pointee(initial),
            write_lock: Mutex::new(()),
            last_written_bytes: Mutex::new(last_written),
        })
    }

    /// Path to `victory.toml`.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Folder containing `victory.toml`.
    pub fn folder(&self) -> &Path {
        self.path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
    }

    /// Lock-free per-frame snapshot read.
    pub fn snapshot(&self) -> arc_swap::Guard<Arc<Settings>> {
        self.snapshot.load()
    }

    /// Returns the last bytes written by this store (used by [`crate::FileWatcher`]).
    pub(crate) fn last_written_bytes(&self) -> Vec<u8> {
        self.last_written_bytes.lock().clone()
    }

    /// Reloads `victory.toml` from disk and swaps in an updated [`Settings`] snapshot.
    pub fn reload(&self) -> Result<()> {
        let _guard = self.write_lock.lock();
        let parsed = read_settings_file(&self.path)?;
        let current = self.snapshot.load();
        let next = resolve_all(
            &parsed.values,
            &*self.env,
            &self.caps,
            parsed.pending,
            current.startup_toast.clone(),
        );
        *self.last_written_bytes.lock() = parsed.raw_bytes;
        self.snapshot.store(Arc::new(next));
        Ok(())
    }

    /// Sets `key = value` in `victory.toml` and refreshes the snapshot.
    /// For `Apply::Restart` settings, pass `stage_pending = true` so a crash
    /// before the first presented frame reverts `key` automatically on restart.
    pub fn set_value(&self, key: &str, new_value: &str, stage_pending: bool) -> Result<Apply> {
        let meta = meta_for(key).ok_or_else(|| anyhow::anyhow!("unknown setting {key}"))?;
        let _guard = self.write_lock.lock();
        let mut parsed = read_settings_file(&self.path)?;

        let mut edit = SettingsEdit::default();
        if stage_pending && meta.apply == Apply::Restart {
            let prev = parsed
                .values
                .get(key)
                .cloned()
                .unwrap_or_else(|| meta.default.to_owned());
            edit.pending = Some(Some(key.to_owned()));
            edit.pending_previous = Some(Some(prev));
            parsed.pending = Some(key.to_owned());
        }
        edit.updates
            .insert(key.to_owned(), Some(new_value.to_owned()));
        parsed.values.insert(key.to_owned(), new_value.to_owned());

        let written = write_settings_edit(&self.path, &edit)?;
        *self.last_written_bytes.lock() = written;

        let prev_snap = self.snapshot.load();
        let next = resolve_all(
            &parsed.values,
            &*self.env,
            &self.caps,
            parsed.pending,
            prev_snap.startup_toast.clone(),
        );
        self.snapshot.store(Arc::new(next));
        Ok(meta.apply)
    }

    /// Clears `pending` once the first frame presents cleanly after a restart.
    pub fn clear_pending(&self) -> Result<()> {
        let _guard = self.write_lock.lock();
        let parsed = read_settings_file(&self.path)?;
        if parsed.pending.is_none() && parsed.pending_previous.is_none() {
            return Ok(());
        }
        let edit = SettingsEdit {
            pending: Some(None),
            pending_previous: Some(None),
            ..Default::default()
        };
        let written = write_settings_edit(&self.path, &edit)?;
        *self.last_written_bytes.lock() = written;

        let prev_snap = self.snapshot.load();
        let next = resolve_all(
            &parsed.values,
            &*self.env,
            &self.caps,
            None,
            prev_snap.startup_toast.clone(),
        );
        self.snapshot.store(Arc::new(next));
        Ok(())
    }

    /// Resets all registered settings in `victory.toml` back to their defaults
    /// while preserving unknown keys and comments.
    pub fn reset_defaults(&self) -> Result<()> {
        let _guard = self.write_lock.lock();
        let mut parsed = read_settings_file(&self.path)?;
        let mut updates: BTreeMap<String, Option<String>> = BTreeMap::new();
        for meta in REGISTRY {
            parsed.values.remove(meta.key);
            updates.insert(meta.key.to_owned(), None);
        }
        let edit = SettingsEdit {
            updates,
            pending: Some(None),
            pending_previous: Some(None),
        };
        let written = write_settings_edit(&self.path, &edit)?;
        *self.last_written_bytes.lock() = written;

        let prev_snap = self.snapshot.load();
        let next = resolve_all(
            &parsed.values,
            &*self.env,
            &self.caps,
            None,
            prev_snap.startup_toast.clone(),
        );
        self.snapshot.store(Arc::new(next));
        Ok(())
    }
}
