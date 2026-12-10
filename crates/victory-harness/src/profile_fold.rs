//! Folding and tables for `--profile-threads`: raw stack samples to collapsed stacks (`a;b;c N`,
//! outermost first, the flame-graph input format) and a top-N table of self and inclusive samples.
//! Pure data in, lines out: the sampler and the symbolizer live in `profiler.rs`.

use std::collections::{BTreeMap, HashMap};

/// One sample: the stopped thread's `rip` and the return-address candidates found on its stack
/// (innermost first, `ptrace_frames::scan`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sample {
    pub rip: u64,
    pub rets: Vec<u64>,
}

/// A frame name for folding: the symbol of `file+0xoff symbol (file:line)`, without `;` or spaces
/// that would break the format.
pub fn frame_key(name: &str) -> String {
    let sym = match name.split_once(' ') {
        Some((head, rest)) if head.contains("+0x") => rest,
        _ => name,
    };
    let sym = sym.rsplit_once(" (").map_or(sym, |(s, _)| s);
    sym.replace(';', ":").replace(' ', "_")
}

/// One thread's folded stacks, sorted by count.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Folded {
    pub thread: String,
    pub samples: u64,
    /// `stack -> count`, the stack as `a;b;c` outermost first.
    pub stacks: BTreeMap<String, u64>,
}

impl Folded {
    /// `name` turns an address into its frame (memoised by the caller).
    pub fn fold(thread: &str, samples: &[Sample], name: &mut dyn FnMut(u64) -> String) -> Folded {
        let mut memo: HashMap<u64, String> = HashMap::new();
        let mut key = |a: u64| memo.entry(a).or_insert_with(|| frame_key(&name(a))).clone();
        let mut f = Folded { thread: thread.to_owned(), samples: samples.len() as u64, ..Folded::default() };
        for s in samples {
            let mut frames: Vec<String> = s.rets.iter().rev().map(|a| key(*a)).collect();
            frames.push(key(s.rip));
            *f.stacks.entry(frames.join(";")).or_insert(0) += 1;
        }
        f
    }

    /// The `.folded` file's text, hottest first.
    pub fn text(&self) -> String {
        let mut v: Vec<(&String, &u64)> = self.stacks.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        v.iter().map(|(s, n)| format!("{s} {n}\n")).collect()
    }

    /// `(frame, self, inclusive)`, by inclusive then self, at most `top` rows. A frame that appears
    /// twice in one stack (recursion) counts once inclusive.
    pub fn table(&self, top: usize) -> Vec<(String, u64, u64)> {
        let mut rows: HashMap<&str, (u64, u64)> = HashMap::new();
        for (stack, n) in &self.stacks {
            let frames: Vec<&str> = stack.split(';').collect();
            if let Some(leaf) = frames.last() {
                rows.entry(leaf).or_default().0 += n;
            }
            let mut seen: Vec<&str> = Vec::new();
            for f in frames {
                if !seen.contains(&f) {
                    seen.push(f);
                    rows.entry(f).or_default().1 += n;
                }
            }
        }
        let mut v: Vec<(String, u64, u64)> = rows.into_iter().map(|(k, (s, i))| (k.to_owned(), s, i)).collect();
        v.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1)).then(a.0.cmp(&b.0)));
        v.truncate(top);
        v
    }

    pub fn lines(&self, top: usize) -> Vec<String> {
        let n = self.samples.max(1) as f64;
        let mut out = vec![format!("  thread {}: {} samples   {:>7} {:>7}  frame (self / inclusive % of samples)", self.thread, self.samples, "self", "incl")];
        for (frame, s, i) in self.table(top) {
            out.push(format!("    {:>6.1}% {:>6.1}%  {}", 100.0 * s as f64 / n, 100.0 * i as f64 / n, crate::blocker_parse::short(&frame, 110)));
        }
        out
    }
}

/// `*` and `?` glob match of a thread name.
pub fn glob(pattern: &str, text: &str) -> bool {
    fn go(p: &[u8], t: &[u8]) -> bool {
        match (p.first(), t.first()) {
            (None, None) => true,
            (Some(b'*'), _) => go(&p[1..], t) || (!t.is_empty() && go(p, &t[1..])),
            (Some(b'?'), Some(_)) => go(&p[1..], &t[1..]),
            (Some(a), Some(b)) if a == b => go(&p[1..], &t[1..]),
            _ => false,
        }
    }
    go(pattern.as_bytes(), text.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(a: u64) -> String {
        match a {
            1 => "victory+0x10 main::run (main.rs:1)".into(),
            2 => "victory+0x20 submit".into(),
            3 => "libc.so.6+0x9c20d __lll_lock_wait".into(),
            _ => format!("{a:#x}"),
        }
    }

    fn samples() -> Vec<Sample> {
        vec![
            Sample { rip: 3, rets: vec![2, 1] },
            Sample { rip: 3, rets: vec![2, 1] },
            Sample { rip: 2, rets: vec![1] },
            Sample { rip: 2, rets: vec![2, 1] },
        ]
    }

    #[test]
    fn frames_lose_file_prefix_and_line() {
        assert_eq!(frame_key("victory+0x10 main::run (main.rs:1)"), "main::run");
        assert_eq!(frame_key("libc.so.6+0x1 a b;c"), "a_b:c");
        assert_eq!(frame_key("0x7f00"), "0x7f00");
    }

    #[test]
    fn folds_outermost_first_and_counts() {
        let f = Folded::fold("title-main", &samples(), &mut names);
        assert_eq!(f.samples, 4);
        assert_eq!(f.stacks["main::run;submit;__lll_lock_wait"], 2);
        assert_eq!(f.stacks["main::run;submit"], 1);
        assert_eq!(f.stacks["main::run;submit;submit"], 1);
        assert!(f.text().starts_with("main::run;submit;__lll_lock_wait 2\n"));
    }

    #[test]
    fn table_is_self_and_inclusive_with_recursion_counted_once() {
        let f = Folded::fold("t", &samples(), &mut names);
        let t = f.table(30);
        let row = |n: &str| t.iter().find(|r| r.0 == n).cloned().unwrap();
        assert_eq!(row("main::run"), ("main::run".into(), 0, 4));
        assert_eq!(row("submit"), ("submit".into(), 2, 4), "4 samples contain submit once or twice; self = leaf");
        assert_eq!(row("__lll_lock_wait"), ("__lll_lock_wait".into(), 2, 2));
        assert_eq!(t[0].0, "submit", "ties on inclusive go to the larger self");
        assert!(f.lines(30)[1].contains("submit"));
        assert_eq!(f.table(1).len(), 1);
    }

    #[test]
    fn globs_match_thread_names() {
        assert!(glob("guest-*", "guest-20"));
        assert!(glob("title-main", "title-main"));
        assert!(glob("*main", "title-main"));
        assert!(glob("guest-2?", "guest-20"));
        assert!(!glob("guest-*", "title-main"));
        assert!(!glob("title", "title-main"));
    }
}
