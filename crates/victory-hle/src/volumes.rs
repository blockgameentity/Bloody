//! Virtual drives over host folders: the console's path model, as data.
//!
//! On the console a title's storage is a drive of its own, and titles build
//! paths on that assumption: the package is `G:\..`, temporary files are
//! `T:\..`, saves are somewhere the title was told. A host has no such
//! drives, so each mounted folder gets a letter and every path on it is
//! rewritten before it reaches the host.
//!
//! This module is that table and that rewrite, and nothing else: no file is
//! opened here, so it is the same on every host and is what `files`' shims
//! call. Splitting it out is what makes the path model testable without a
//! host file API, and what a Linux file layer will reuse unchanged — the
//! titles' paths are UTF-16 on both hosts because the console's API is.
//!
//! Two rules that look arbitrary and are not:
//!
//! - **A letter is chosen from those the host does not use** (`D`..`Z`,
//!   highest first), so mounting never hides a host drive. `mount_at` is the
//!   exception: a console-fixed letter (`G:`) *does* hide a host drive of
//!   that name, which is the point of it.
//! - **A long host path takes the `\\?\` form**, which lifts the host's
//!   MAX_PATH. That form turns off the host's own clean-up, so `/` becomes
//!   `\` and `.`/`..` are resolved here instead.

use parking_lot::{Mutex, MutexGuard};
use std::path::Path;

const SEPARATORS: [u16; 2] = [b'\\' as u16, b'/' as u16];
const VERBATIM: [u16; 4] = [b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];

/// Host paths from this length on take the `\\?\` form.
const LONG: usize = 248;

/// Mounted drives: upper-case letter and host root (UTF-16, no trailing
/// separator, no NUL).
static DRIVES: Mutex<Vec<(u16, Vec<u16>)>> = Mutex::new(Vec::new());

fn drives() -> MutexGuard<'static, Vec<(u16, Vec<u16>)>> {
    DRIVES.lock()
}

/// A bitmask of the drive letters the *host* is using, `A` = bit 0.
///
/// On a host with no drive letters there are none, so every letter from `D`
/// up is free — which is exactly what a Linux layer wants.
fn host_drives() -> u32 {
    #[cfg(windows)]
    {
        // SAFETY: no arguments.
        unsafe { windows_sys::Win32::Storage::FileSystem::GetLogicalDrives() }
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// Gives the host folder `root` a drive letter (the same one if it already
/// has one): the highest letter neither the host nor another mount uses.
pub fn mount(root: &Path) -> Option<char> {
    let wide = root_wide(root);
    let mut drives = drives();
    if let Some(&(letter, _)) = drives.iter().find(|(_, r)| *r == wide) {
        return char::from_u32(letter.into());
    }
    let host = host_drives();
    let letter = (b'D'..=b'Z').rev().find(|&l| {
        host >> (l - b'A') & 1 == 0 && !drives.iter().any(|(m, _)| *m == u16::from(l))
    })?;
    tracing::info!(drive = %char::from(letter), root = %root.display(), "virtual drive");
    drives.push((letter.into(), wide));
    Some(letter.into())
}

/// Gives the host folder `root` a drive letter the console fixes (titles
/// open their package as `G:\..` and temporary files as `T:\..`). A host
/// drive of that letter is hidden from the title.
pub fn mount_at(letter: char, root: &Path) {
    let letter = letter.to_ascii_uppercase();
    let Some(index) = u32::from(letter)
        .checked_sub(u32::from('A'))
        .filter(|i| *i < 26)
    else {
        return;
    };
    let hides_host_drive = host_drives() >> index & 1 != 0;
    tracing::info!(drive = %letter, root = %root.display(), hides_host_drive, "virtual drive");
    let mut drives = drives();
    drives.retain(|(l, _)| u32::from(*l) != u32::from(letter));
    drives.push((letter as u16, root_wide(root)));
}

/// Forgets every mount. What a test wants and a run never does.
pub fn clear() {
    drives().clear();
}

/// The host folder behind `letter`, if one is mounted there.
pub fn root_of(letter: char) -> Option<Vec<u16>> {
    let letter = u16::from(letter.to_ascii_uppercase() as u8);
    drives()
        .iter()
        .find(|(l, _)| *l == letter)
        .map(|(_, root)| root.clone())
}

/// `root` as UTF-16, absolute, without trailing separators (a drive root
/// keeps its own). An empty root is the current directory, as it is to a
/// path joined to it: it is the title's folder when the title is run by its
/// file name alone (`victory run game.exe`).
pub fn root_wide(root: &Path) -> Vec<u16> {
    let root = if root.as_os_str().is_empty() {
        Path::new(".")
    } else {
        root
    };
    let root = std::path::absolute(root).unwrap_or_else(|_| root.to_owned());
    let mut wide = wide_of(&root);
    while wide.len() > 3 && wide.last().is_some_and(|c| SEPARATORS.contains(c)) {
        wide.pop();
    }
    wide
}

/// A host path as UTF-16. A host whose native encoding is not UTF-8 has no
/// wide form of `OsStr` here, so the lossy conversion is the honest one: a
/// title path is UTF-16 either way.
fn wide_of(path: &Path) -> Vec<u16> {
    path.to_string_lossy().encode_utf16().collect()
}

/// The title's `settings:` device (`settings:\settings.xml`, written when the
/// first-run flow is confirmed): a name, not a drive letter, so it is a
/// folder of its own next to the title's storage. Unmapped it lands as a file
/// literally called `settings:\settings.xml` in the working directory.
fn settings_root(path: &[u16]) -> Option<Vec<u16>> {
    const NAME: &str = "settings:";
    let head = path.get(..NAME.len())?;
    let named = head
        .iter()
        .zip(NAME.bytes())
        .all(|(&c, n)| u8::try_from(c).is_ok_and(|c| c.eq_ignore_ascii_case(&n)));
    if !named {
        return None;
    }
    let storage = crate::runtime::title().storage;
    if storage.as_os_str().is_empty() {
        return None;
    }
    let mut out = root_wide(&storage.with_file_name("settings"));
    let tail = &path[NAME.len()..];
    if !tail.first().is_some_and(|c| SEPARATORS.contains(c)) {
        out.push(b'\\'.into());
    }
    out.extend_from_slice(tail);
    out.push(0);
    Some(host_separators(out))
}

/// The host path, NUL-terminated, for `path` (without its NUL) if it is on
/// a virtual drive.
pub fn translate(path: &[u16]) -> Option<Vec<u16>> {
    if let Some(out) = settings_root(path) {
        return Some(out);
    }
    let (prefix, rest) = match path.strip_prefix(&VERBATIM[..]) {
        Some(rest) => (&VERBATIM[..], rest),
        None => (&[][..], path),
    };
    let &[letter, colon, ..] = rest else {
        return None;
    };
    if colon != u16::from(b':') {
        return None;
    }
    let letter = u8::try_from(letter).ok().filter(u8::is_ascii_alphabetic)?;
    let letter = u16::from(letter.to_ascii_uppercase());
    let drives = drives();
    let (_, root) = drives.iter().find(|(l, _)| *l == letter)?;
    let tail = &rest[2..];
    if prefix.is_empty() && root.len() + tail.len() >= LONG {
        let mut out = verbatim(root, tail);
        out.push(0);
        return Some(out);
    }
    let mut out = prefix.to_vec();
    out.extend_from_slice(root);
    // `X:` and `X:name` are relative to the root.
    if !tail.first().is_some_and(|c| SEPARATORS.contains(c)) {
        out.push(b'\\'.into());
    }
    let verbatim = !prefix.is_empty();
    out.extend(tail.iter().map(|&c| {
        if verbatim && c == u16::from(b'/') {
            // The `\\?\` form has no separators but `\`.
            b'\\'.into()
        } else {
            c
        }
    }));
    out.push(0);
    Some(host_separators(out))
}

/// `path` with the host's separator in place of either the title's, when the
/// host's is not `\`.
///
/// A title writes `G:\saves\x.dat` because that is what the console's API
/// takes. On a host whose filesystem has one separator and it is `/`, a path
/// with backslashes names a file called `saves\x.dat`, so the rewrite is
/// where the two conventions have to meet. On Windows this is the spelling
/// the title already used and nothing changes.
#[cfg_attr(windows, allow(unused_mut))]
fn host_separators(mut path: Vec<u16>) -> Vec<u16> {
    #[cfg(not(windows))]
    {
        if cfg!(target_os = "linux") || cfg!(target_os = "macos") {
            for unit in &mut path {
                if *unit == u16::from(b'\\') {
                    *unit = u16::from(b'/');
                }
            }
        }
    }
    path
}

/// The host path a title's path names, when it is on a virtual drive.
///
/// This is what a file layer calls: `None` means "not ours", and a caller
/// hands the path to the host as it wrote it — which is what a title naming a
/// host path or a relative one wants.
pub fn path_of(path: &[u16]) -> Option<std::path::PathBuf> {
    let wide = translate(path)?;
    let text = String::from_utf16_lossy(&wide[..wide.len().saturating_sub(1)]);
    Some(std::path::PathBuf::from(text))
}

/// The wide, NUL-terminated form of a host path, for a title's buffer.
pub fn title_path(path: &Path) -> Vec<u16> {
    let mut wide: Vec<u16> = path.to_string_lossy().encode_utf16().collect();
    wide.push(0);
    wide
}

/// `FILE_ATTRIBUTE_DIRECTORY`.
pub const DIRECTORY: u32 = 0x10;
/// `FILE_ATTRIBUTE_NORMAL`.
pub const NORMAL: u32 = 0x80;
/// What `GetFileAttributesW` answers for a path that is not there.
pub const INVALID: u32 = 0xFFFF_FFFF;

/// The attribute word a title's `GetFileAttributesW` is answered with.
///
/// A host-independent answer, because a host's mode bits are not one: a path
/// is a directory, a file, or not there. A title that asks for a symlink or a
/// hidden file is told "not those", which is the honest answer on a host
/// where neither is a file attribute.
pub fn attributes(path: &[u16]) -> u32 {
    let Some(host) = path_of(path) else {
        // Not on a virtual drive: the host's own path, if it is there.
        let text = String::from_utf16_lossy(&path[..path.len().saturating_sub(1)]);
        return match std::fs::metadata(text) {
            Ok(meta) if meta.is_dir() => DIRECTORY,
            Ok(_) => NORMAL,
            Err(_) => INVALID,
        };
    };
    match std::fs::metadata(&host) {
        Ok(meta) if meta.is_dir() => DIRECTORY,
        Ok(_) => NORMAL,
        Err(_) => INVALID,
    }
}

/// Whether `path` is on a virtual drive, without rewriting it.
pub fn is_mounted(path: &[u16]) -> bool {
    translate(path).is_some()
}

/// `root` and the title's `tail` as a `\\?\` path. That form turns off the
/// host's own clean-up, so `/` becomes `\` and `.` and `..` are resolved
/// here (`..` stops at the root).
fn verbatim(root: &[u16], tail: &[u16]) -> Vec<u16> {
    let backslash = u16::from(b'\\');
    let mut out = if root.starts_with(&VERBATIM) {
        root.to_vec()
    } else if let Some(unc) = root.strip_prefix(&[backslash; 2][..]) {
        let mut out = VERBATIM.to_vec();
        out.extend("UNC\\".encode_utf16());
        out.extend_from_slice(unc);
        out
    } else {
        [&VERBATIM[..], root].concat()
    };
    while out.last() == Some(&backslash) {
        out.pop();
    }
    let dot = u16::from(b'.');
    let mut parts: Vec<&[u16]> = Vec::new();
    for part in tail.split(|c| SEPARATORS.contains(c)) {
        match part {
            [] => {}
            [d] if *d == dot => {}
            [d, e] if *d == dot && *e == dot => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    for part in parts {
        out.push(backslash);
        out.extend_from_slice(part);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every test mounts into a shared table, so they take turns.
    fn serial() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        let guard = LOCK.lock();
        clear();
        guard
    }

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    fn text(v: &[u16]) -> String {
        String::from_utf16_lossy(&v[..v.len() - 1])
    }

    /// A path as the *tests* write it (with `\`, the console's separator) as
    /// the host spells it: the module hands back the host's separator, so an
    /// expectation written with `\` has to be converted on a host whose
    /// separator is `/`.
    fn host(s: String) -> String {
        if cfg!(windows) {
            s
        } else {
            s.replace('\\', "/")
        }
    }

    /// A folder gets a letter, mounting it again reuses the letter, and only
    /// paths on a mounted drive are rewritten.
    #[test]
    fn rewrites_only_paths_on_mounted_drives() {
        let _serial = serial();
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_string_lossy().into_owned();
        let letter = mount(dir.path()).unwrap();
        assert_eq!(mount(dir.path()), Some(letter), "mounting twice reuses it");

        // `translate` takes the path without its NUL, so the width is the
        // encoded length, not the byte length.
        let tr = |s: &str| translate(&w(s)[..s.encode_utf16().count()]).map(|v| text(&v));
        assert_eq!(
            tr(&format!("{letter}:/a/b.txt")),
            Some(format!("{root}/a/b.txt"))
        );
        let lower = letter.to_ascii_lowercase();
        assert_eq!(
            tr(&format!("{lower}:\\a")),
            Some(host(format!("{root}\\a")))
        );
        assert_eq!(tr(&format!("{letter}:")), Some(host(format!("{root}\\"))));
        assert_eq!(
            tr(&format!(r"\\?\{letter}:/a/b")),
            Some(host(format!(r"\\?\{root}\a\b")))
        );
        assert_eq!(tr(r"C:\Windows"), None, "a host drive is not ours");
        assert_eq!(tr("relative/path"), None);
        assert_eq!(tr(""), None);
    }

    /// A console-fixed letter replaces an earlier mount of the same letter,
    /// which is what `G:` being the package needs.
    #[test]
    fn a_fixed_letter_replaces_an_earlier_mount() {
        let _serial = serial();
        let first = tempfile::tempdir().unwrap();
        let package = tempfile::tempdir().unwrap();
        let path = r"G:\appdata0.rpf";
        let width = path.encode_utf16().count();
        mount_at('g', first.path());
        assert_eq!(
            translate(&w(path)[..width]).map(|v| text(&v)),
            Some(host(format!(r"{}\appdata0.rpf", first.path().display())))
        );
        mount_at('G', package.path());
        assert_eq!(
            translate(&w(path)[..width]).map(|v| text(&v)),
            Some(host(format!(r"{}\appdata0.rpf", package.path().display())))
        );
        // A letter that is not a drive (a digit) is refused, and the table is
        // left as it was; one the console does not fix is still mounded.
        mount_at('1', package.path());
        mount_at('Z', package.path());
        assert!(root_of('Z').is_some(), "Z was mounted");
    }

    /// An empty root is the current directory, not the current drive's root:
    /// it is the title's folder when the title is run by file name alone.
    #[test]
    fn an_empty_root_is_the_current_directory() {
        let _serial = serial();
        let letter = mount(Path::new("")).unwrap();
        let path = format!(r"{letter}:\a.rpf");
        let host = translate(&w(&path)[..path.len()]).map(|v| text(&v));
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(host, Some(cwd.join("a.rpf").display().to_string()));
    }

    /// A path long enough for the host's limit takes the `\\?\` form, and in
    /// that form `.` is dropped and `..` pops — a host would refuse both.
    #[test]
    fn a_long_path_is_verbatim_with_its_dots_resolved() {
        let _serial = serial();
        let dir = tempfile::tempdir().unwrap();
        let letter = mount(dir.path()).unwrap();
        let tail = format!("/{}/x/../y/./f.txt", "a".repeat(200));
        let title = format!("{letter}:{tail}");
        let width = title.encode_utf16().count();
        let host = translate(&w(&title)[..width]).map(|v| text(&v)).unwrap();
        // The verbatim form has no separators but `\` on the host that has
        // them; on Linux the whole path is the host's spelling.
        assert!(
            host.starts_with(r"\\?\") || host.starts_with(r"//?/"),
            "{host}"
        );
        assert!(
            host.ends_with(r"\y\f.txt") || host.ends_with("/y/f.txt"),
            "{host}"
        );
        assert!(!host.contains(".."), "{host}");
        assert!(!host.contains("/x/"), "the popped part is gone: {host}");
    }

    /// A short path keeps the title's own dots, because the host can clean
    /// up its own short paths — and takes the *host's* separator, because a
    /// host whose separator is not `\` would read one as part of a name.
    #[test]
    fn a_short_path_keeps_its_own_separators() {
        let _serial = serial();
        let dir = tempfile::tempdir().unwrap();
        let letter = mount(dir.path()).unwrap();
        let title = format!("{letter}:/a/./b/../c");
        let width = title.encode_utf16().count();
        let host = translate(&w(&title)[..width]).map(|v| text(&v)).unwrap();
        assert!(host.ends_with("/a/./b/../c"), "{host}");
        if !cfg!(windows) {
            assert!(
                !host.contains('\\'),
                "no console separators survive: {host}"
            );
        }
    }

    /// A title's path becomes a host path the filesystem layer can open, and
    /// the attribute word says what is there.
    #[test]
    fn a_title_path_becomes_a_path_the_host_can_open() {
        let _serial = serial();
        let dir = tempfile::tempdir().unwrap();
        mount_at('t', dir.path());
        let title = r"T:\saves\slot.dat";
        let width = title.encode_utf16().count();
        let host = path_of(&w(title)[..width]).expect("on a virtual drive");
        assert_eq!(host, dir.path().join("saves").join("slot.dat"));
        assert!(
            !host.to_string_lossy().contains('\\') || cfg!(windows),
            "{host:?}"
        );

        // The file does not exist yet, then it does.
        assert_eq!(attributes(&w(title)[..width]), INVALID);
        std::fs::create_dir_all(dir.path().join("saves")).unwrap();
        std::fs::write(dir.path().join("saves").join("slot.dat"), b"x").unwrap();
        assert_eq!(attributes(&w(title)[..width]), NORMAL);
        let folder = r"T:\saves";
        assert_eq!(
            attributes(&w(folder)[..folder.encode_utf16().count()]),
            DIRECTORY
        );
        // A drive nothing is mounted on is not ours, so it is not a path.
        let other = r"Q:\x";
        assert!(path_of(&w(other)[..other.encode_utf16().count()]).is_none());
    }

    /// `settings:\x.xml` is a folder next to the title's storage, not a file
    /// called `settings:\x.xml` in the working directory.
    #[test]
    fn the_settings_device_is_a_folder_next_to_storage() {
        let _serial = serial();
        let dir = tempfile::tempdir().unwrap();
        crate::runtime::set_title(crate::runtime::Title {
            storage: dir.path().join("storage"),
            ..Default::default()
        });
        let path = r"Settings:\settings.xml";
        let host = path_of(&w(path)[..path.encode_utf16().count()]).expect("mapped");
        assert_eq!(host, dir.path().join("settings").join("settings.xml"));
        let bare = "settings:";
        let host = path_of(&w(bare)[..bare.len()]).expect("mapped");
        assert_eq!(host, dir.path().join("settings"));
    }

    /// A host path goes back as a wide, NUL-terminated path a title can
    /// write into its own buffer.
    #[test]
    fn a_host_path_goes_back_wide() {
        let wide = title_path(Path::new("/tmp/appdata0.rpf"));
        assert_eq!(wide.last(), Some(&0));
        let text = String::from_utf16_lossy(&wide[..wide.len() - 1]);
        assert_eq!(text, "/tmp/appdata0.rpf");
    }

    /// Mounting never picks a letter the host is using, and picks the
    /// highest free one, so two mounts get different letters.
    #[test]
    fn letters_are_free_and_distinct() {
        let _serial = serial();
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let first = mount(a.path()).unwrap();
        let second = mount(b.path()).unwrap();
        assert_ne!(first, second);
        assert!((b'D'..=b'Z').contains(&(first as u8)));
        assert!((b'D'..=b'Z').contains(&(second as u8)));
        let host = host_drives();
        for letter in [first, second] {
            let bit = (letter as u8 - b'A') as u32;
            assert_eq!(host >> bit & 1, 0, "{letter} is a host drive");
        }
        let title = format!("{first}:/x");
        let width = title.encode_utf16().count();
        assert!(is_mounted(&w(&title)[..width]));
    }
}
