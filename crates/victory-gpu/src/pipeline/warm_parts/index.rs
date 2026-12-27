//! What was prepared, in the translator build's own SPIR-V folder: a new translator starts afresh, and the pruning of old
//! builds takes the index along. Lines are appended as things happen, so a killed pass keeps everything but what it was at.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use parking_lot::Mutex;

pub const FILE: &str = "warm-parts.idx";
/// What the last pass said, for the soak's report.
pub const SUMMARY: &str = "warm-parts.txt";
/// A program started this often and never finished takes the driver or the translator down, or too long.
const TRIES: u32 = 3;

pub(super) struct Index {
    settled: HashMap<String, bool>,
    tries: HashMap<String, u32>,
    file: Mutex<Option<std::fs::File>>,
}

/// Program -> `true` when it is prepared, `false` when it is given up; and how often the others were begun in vain.
type State = (HashMap<String, bool>, HashMap<String, u32>);

fn parse(text: &str, identity: &str) -> Option<State> {
    let mut lines = text.lines();
    if lines.next()? != format!("identity {identity}") {
        return None;
    }
    let (mut settled, mut tries) = (HashMap::new(), HashMap::<String, u32>::new());
    for line in lines {
        match line.split_once(' ') {
            Some(("+", h)) => {
                let n = tries.entry(h.to_owned()).or_default();
                *n += 1;
                if *n >= TRIES {
                    settled.entry(h.to_owned()).or_insert(false);
                }
            }
            Some(("=", h)) => _ = settled.insert(h.to_owned(), true),
            Some(("!", h)) => _ = settled.insert(h.to_owned(), false),
            Some(("-", h)) => {
                if let Some(n) = tries.get_mut(h) {
                    *n = n.saturating_sub(1);
                }
                // Undone by a restart of the process, not by the program.
                if settled.get(h) == Some(&false) {
                    settled.remove(h);
                }
            }
            _ => {}
        }
    }
    tries.retain(|h, n| *n > 0 && !settled.contains_key(h));
    Some((settled, tries))
}

/// The sizes of the translations `text` says were written.
pub(super) fn bytes(text: &str) -> u64 {
    text.lines().filter_map(|l| l.strip_prefix("b ")?.parse::<u64>().ok()).sum()
}

impl Index {
    /// The index in `dir`, emptied when it belongs to another pipeline store or other create flags.
    pub(super) fn open(dir: &Path, identity: &str) -> Index {
        let path = dir.join(FILE);
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let state = parse(&text, identity);
        if state.is_none() {
            // The translations are still there, whatever became of the parts.
            let _ = std::fs::write(&path, format!("identity {identity}\nb {}\n", bytes(&text)));
        }
        let file = std::fs::OpenOptions::new().append(true).open(&path).ok();
        let (settled, tries) = state.unwrap_or_default();
        Index { settled, tries, file: Mutex::new(file) }
    }

    pub(super) fn settled(&self, hash: &str) -> Option<bool> {
        self.settled.get(hash).copied()
    }

    /// Passes that ended while it was running: such programs go last, so a pass that a game load cuts short does not use up
    /// the tries of the same first programs each time, and one that takes the driver down holds up nobody.
    pub(super) fn tries(&self, hash: &str) -> u32 {
        self.tries.get(hash).copied().unwrap_or(0)
    }

    /// `+` begun, `=` prepared, `!` given up, `-` not its fault: again; `b` and a size: a translation was written.
    pub(super) fn note(&self, mark: char, what: &str) {
        if let Some(f) = self.file.lock().as_mut() {
            let _ = f.write_all(format!("{mark} {what}\n").as_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_goes_on_where_the_last_one_stopped() {
        let dir = std::env::temp_dir().join(format!("warm-parts-idx-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let one = Index::open(&dir, "a");
        assert_eq!(one.settled("p"), None);
        one.note('+', "p");
        one.note('=', "p");
        one.note('+', "cut");
        one.note('b', "77");
        drop(one);
        let two = Index::open(&dir, "a");
        assert_eq!((two.settled("p"), two.settled("cut")), (Some(true), None), "what was cut short is made again");
        assert_eq!((two.tries("p"), two.tries("cut")), (0, 1), "after the others");
        drop(two);
        assert_eq!(Index::open(&dir, "b").settled("p"), None, "another store holds none of it");
        assert_eq!(Index::open(&dir, "a").settled("p"), None);
        assert_eq!(bytes(&std::fs::read_to_string(dir.join(FILE)).unwrap()), 77, "the translations still fill the disk");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_program_that_never_ends_is_left_out_but_a_restart_is_not_held_against_it() {
        let of = |lines: &str| parse(&format!("identity a\n{lines}"), "a").unwrap().0.get("p").copied();
        assert_eq!(of("+ p\n+ p\n"), None);
        assert_eq!(of("+ p\n+ p\n+ p\n"), Some(false));
        assert_eq!(of("+ p\n- p\n+ p\n- p\n+ p\n- p\n+ p\n"), None);
        assert_eq!(of("+ p\n! p\n"), Some(false));
        assert!(parse("", "a").is_none());
    }
}
