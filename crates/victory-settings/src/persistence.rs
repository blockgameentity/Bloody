//! `victory.toml` reading, `toml_edit` in-place editing, `.bak` backups, and
//! atomic `NamedTempFile::persist` writes.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result};
use toml_edit::{DocumentMut, Item, Table, value};

/// Default configuration filename stored under `<data_dir>`.
pub const DEFAULT_FILE_NAME: &str = "victory.toml";

const SETTINGS_SECTION: &str = "settings";
const PENDING_KEY: &str = "pending";
const PENDING_PREV_KEY: &str = "pending_previous";

/// Resolves `<data_dir>/victory.toml` outside the repository.
pub fn default_settings_path() -> Result<PathBuf> {
    let cfg = victory_core::Config::load()?;
    let path = cfg.data_dir.join(DEFAULT_FILE_NAME);
    victory_core::ensure_outside_repo(&path)?;
    Ok(path)
}

/// Parsed contents of `[settings]` from a `victory.toml` file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedSettingsFile {
    pub values: BTreeMap<String, String>,
    pub pending: Option<String>,
    pub pending_previous: Option<String>,
    pub raw_bytes: Vec<u8>,
}

/// Reads `[settings]` from `path` (missing file returns empty defaults).
pub fn read_settings_file(path: &Path) -> Result<ParsedSettingsFile> {
    let raw_bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(ParsedSettingsFile::default());
        }
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let text = std::str::from_utf8(&raw_bytes)
        .with_context(|| format!("{} is not valid UTF-8", path.display()))?;
    let doc: DocumentMut = text
        .parse()
        .with_context(|| format!("parsing {}", path.display()))?;

    let mut out = ParsedSettingsFile {
        raw_bytes,
        ..Default::default()
    };
    if let Some(table) = doc.get(SETTINGS_SECTION).and_then(Item::as_table) {
        for (k, item) in table.iter() {
            let Some(s) = item_as_setting_string(item) else {
                continue;
            };
            match k {
                PENDING_KEY => out.pending = (!s.is_empty()).then_some(s),
                PENDING_PREV_KEY => out.pending_previous = Some(s),
                _ => {
                    out.values.insert(k.to_owned(), s);
                }
            }
        }
    }
    Ok(out)
}

fn item_as_setting_string(item: &Item) -> Option<String> {
    let v = item.as_value()?;
    if let Some(s) = v.as_str() {
        return Some(s.to_owned());
    }
    if let Some(b) = v.as_bool() {
        return Some(if b { "1" } else { "0" }.to_owned());
    }
    v.as_integer().map(|i| i.to_string())
}

/// Desired mutation to `[settings]` inside `victory.toml`.
#[derive(Debug, Clone, Default)]
pub(crate) struct SettingsEdit {
    /// Key updates (`Some(val)` sets, `None` removes). Keys absent from `set`
    /// (including unknown keys from newer builds) are preserved untouched.
    pub updates: BTreeMap<String, Option<String>>,
    /// `Some(Some(k))` sets `pending = k`; `Some(None)` removes `pending`;
    /// `None` leaves `pending` untouched.
    pub pending: Option<Option<String>>,
    pub pending_previous: Option<Option<String>>,
}

/// Applies `edit` to `path` via `toml_edit`, preserving comments, key order,
/// and unknown keys, writing `victory.toml.bak` before atomic replace.
/// Returns the exact bytes written so [`super::FileWatcher`] ignores self-saves.
pub(crate) fn write_settings_edit(path: &Path, edit: &SettingsEdit) -> Result<Vec<u8>> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;

    let existing_bytes = match std::fs::read(path) {
        Ok(b) => Some(b),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let mut doc: DocumentMut = match existing_bytes.as_deref() {
        Some(bytes) => {
            let text = std::str::from_utf8(bytes)
                .with_context(|| format!("{} is not valid UTF-8", path.display()))?;
            text.parse()
                .with_context(|| format!("parsing {}", path.display()))?
        }
        None => DocumentMut::new(),
    };

    if !doc.contains_key(SETTINGS_SECTION) {
        doc[SETTINGS_SECTION] = Item::Table(Table::new());
    }
    let table = doc[SETTINGS_SECTION]
        .as_table_mut()
        .context("[settings] in victory.toml is not a table")?;

    for (k, v) in &edit.updates {
        match v {
            Some(s) => {
                table[k.as_str()] = value(s.as_str());
            }
            None => {
                table.remove(k.as_str());
            }
        }
    }
    apply_optional_key(table, PENDING_KEY, edit.pending.as_ref());
    apply_optional_key(table, PENDING_PREV_KEY, edit.pending_previous.as_ref());

    let new_bytes = doc.to_string().into_bytes();

    if let Some(prev) = existing_bytes {
        let bak_path = backup_path(path);
        write_atomic(&bak_path, &prev)
            .with_context(|| format!("writing backup {}", bak_path.display()))?;
    }
    write_atomic(path, &new_bytes).with_context(|| format!("writing {}", path.display()))?;
    Ok(new_bytes)
}

fn apply_optional_key(table: &mut Table, key: &str, op: Option<&Option<String>>) {
    match op {
        Some(Some(val)) => {
            table[key] = value(val.as_str());
        }
        Some(None) => {
            table.remove(key);
        }
        None => {}
    }
}

fn backup_path(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".bak");
    PathBuf::from(os)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

/// Opens `folder` in the host's file manager (`xdg-open`, `explorer`, `open`).
pub fn open_folder(folder: &Path) -> std::io::Result<()> {
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = std::process::Command::new("explorer");
        c.arg(folder);
        c
    };
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = std::process::Command::new("open");
        c.arg(folder);
        c
    };
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let mut cmd = {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(folder);
        c
    };
    let _child = cmd.spawn()?;
    Ok(())
}
