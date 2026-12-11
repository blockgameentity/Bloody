//! Compute programs the driver cannot compile in a sane amount of memory.
//!
//! `indirect_diffuse_lighting:CS_ScreenProbes_ActivateRays` (`19f092b5c239b260`,
//! 3.6 MB of SPIR-V) took one `vkCreateComputePipelines` call, alone, to
//! 20 GB resident + 22 GB swapped before the warm's memory cap stopped it
//! (2026-12-09); a 3.8 MB kernel next to it compiles in 2 s, so size does not
//! predict it. Since the warm builds biggest first, every restart hit it first
//! and the warm never got further; a game load reaching it swaps the machine.
//!
//! So giant compiles are tracked while they run ([`fly`]). When the warm's cap
//! fires, [`blame_in_flight`] appends them to `<pipeline cache>/compute/too-big.txt`:
//! a compile that was alone is `poison` (refused from then on, by runs too), several
//! at once are each a `suspect`, which the next warm compiles one at a time, last.
//! `VICTORY_COMPUTE_POISON=0` ignores the file.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::OnceLock;

use parking_lot::Mutex;

static IN_FLIGHT: Mutex<Vec<String>> = Mutex::new(Vec::new());
static LIST: OnceLock<Listed> = OnceLock::new();

#[derive(Default, Debug, PartialEq)]
pub(crate) struct Listed {
    pub poison: HashSet<String>,
    pub suspect: HashSet<String>,
}

/// Marks `hash` as being compiled until the guard drops.
pub(crate) struct Flight(String);

impl Drop for Flight {
    fn drop(&mut self) {
        let mut flying = IN_FLIGHT.lock();
        if let Some(at) = flying.iter().position(|h| *h == self.0) {
            flying.swap_remove(at);
        }
    }
}

pub(crate) fn fly(hash: &str) -> Flight {
    IN_FLIGHT.lock().push(hash.to_owned());
    Flight(hash.to_owned())
}

fn path() -> Option<PathBuf> {
    Some(super::vk_cache::directory()?.join("compute").join("too-big.txt"))
}

/// The lines [`blame_in_flight`] writes for `flying`.
pub(crate) fn blame_lines(flying: &[String]) -> String {
    let kind = if flying.len() == 1 { "poison" } else { "suspect" };
    flying.iter().map(|h| format!("{kind} {h}\n")).collect()
}

pub(crate) fn parse(text: &str) -> Listed {
    let mut listed = Listed::default();
    for line in text.lines() {
        match line.split_whitespace().collect::<Vec<_>>().as_slice() {
            ["poison", h] => {
                listed.poison.insert((*h).to_owned());
            }
            ["suspect", h] => {
                listed.suspect.insert((*h).to_owned());
            }
            _ => {}
        }
    }
    // A suspect proven guilty is poison only.
    listed.suspect.retain(|h| !listed.poison.contains(h));
    listed
}

/// Records the giant compiles running now (the memory cap fired).
pub(crate) fn blame_in_flight() {
    let flying = IN_FLIGHT.lock().clone();
    let Some(path) = path() else { return };
    if flying.is_empty() {
        return;
    }
    let _ = std::fs::create_dir_all(path.parent().unwrap_or(&path));
    let lines = blame_lines(&flying);
    use std::io::Write as _;
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| f.write_all(lines.as_bytes()));
    match written {
        Ok(()) => eprintln!("compute        blamed in {}: {}", path.display(), lines.trim().replace('\n', ", ")),
        Err(why) => eprintln!("compute        could not write {}: {why}", path.display()),
    }
}

fn listed() -> &'static Listed {
    LIST.get_or_init(|| {
        if std::env::var_os("VICTORY_COMPUTE_POISON").is_some_and(|v| v == "0") {
            return Listed::default();
        }
        path().and_then(|p| std::fs::read_to_string(p).ok()).map(|t| parse(&t)).unwrap_or_default()
    })
}

pub(crate) fn poisoned(hash: &str) -> bool {
    listed().poison.contains(hash)
}

pub(crate) fn suspect(hash: &str) -> bool {
    listed().suspect.contains(hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_compile_alone_is_poison_several_are_suspects() {
        let _serial = crate::test_serial::lock();
        assert_eq!(blame_lines(&["a".into()]), "poison a\n");
        assert_eq!(blame_lines(&["a".into(), "b".into()]), "suspect a\nsuspect b\n");
    }

    #[test]
    fn a_suspect_later_proven_is_only_poison() {
        let _serial = crate::test_serial::lock();
        let l = parse("suspect a\nsuspect b\npoison a\njunk\n\npoison  c\n");
        assert!(l.poison.contains("a") && l.poison.contains("c"));
        assert_eq!(l.suspect, HashSet::from(["b".to_owned()]));
    }

    #[test]
    fn a_flight_leaves_when_it_drops() {
        let _serial = crate::test_serial::lock();
        let f = fly("feedface00000000");
        assert!(IN_FLIGHT.lock().iter().any(|h| h == "feedface00000000"));
        drop(f);
        assert!(!IN_FLIGHT.lock().iter().any(|h| h == "feedface00000000"));
    }
}
