//! "pending at capture": what the compile queue still owed when the capture (or `--dump-at settled`
//! pass dump) was taken, from the child's `pending at capture|dump: frame=N queued=Q pending_binds=P
//! null_binds=B` line (`victory-gpu/src/settled.rs`). A picture taken with work pending is
//! incomplete: lw2's first world frame had 2,727 binds pending and 5,657 `pipe:0x0`.

use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingAt {
    pub what: String,
    pub frame: u64,
    pub queued: u64,
    pub pending_binds: u64,
    pub null_binds: u64,
    /// Of `queued`: jobs a bind waits for, and deferred-tier ones (ray tracing,
    /// screen probes); `None` from a child older than the split.
    pub wanted: Option<u64>,
    pub deferred: Option<u64>,
}

impl PendingAt {
    /// The last such line of `log`.
    pub fn parse(log: &str) -> Option<PendingAt> {
        let line = log.lines().rev().find(|l| l.contains(" pending at capture: frame=") || l.contains(" pending at dump: frame="))?;
        let rest = &line[line.find("pending at ")? + 11..];
        let (what, rest) = rest.split_once(": ")?;
        let num = |key: &str| -> Option<u64> { rest.split_whitespace().find_map(|t| t.strip_prefix(key)?.parse().ok()) };
        Some(PendingAt {
            what: what.to_owned(),
            frame: num("frame=")?,
            queued: num("queued=")?,
            pending_binds: num("pending_binds=")?,
            null_binds: num("null_binds=")?,
            wanted: num("wanted="),
            deferred: num("deferred="),
        })
    }

    pub fn load(log: &Path) -> Option<PendingAt> {
        PendingAt::parse(&std::fs::read_to_string(log).ok()?)
    }

    /// Nothing was owed: the picture is complete as far as compiling goes.
    pub fn complete(&self) -> bool {
        self.queued == 0
    }

    /// `pipe0`: dispatches of the dumped frame bound to no host pipeline (blocker), when known.
    pub fn line(&self, pipe0: Option<u64>) -> String {
        let p0 = pipe0.map_or(String::new(), |n| format!(", {n} dispatches pipe:0x0"));
        let split = match (self.wanted, self.deferred) {
            (Some(w), Some(d)) => format!(" ({w} wanted by a bind, {d} deferred ray-tracing/probe tier)"),
            _ => String::new(),
        };
        let verdict = if self.complete() && pipe0.unwrap_or(0) == 0 {
            "picture complete"
        } else if self.complete() {
            "PICTURE INCOMPLETE (unbound dispatches, empty compile queue)"
        } else if self.deferred == Some(self.queued) && pipe0.unwrap_or(0) == 0 {
            "PICTURE INCOMPLETE (only deferred-tier work pending)"
        } else {
            "PICTURE INCOMPLETE (work was pending)"
        };
        format!(
            "pending at {}  frame {}: {} queued{split}, {} binds waited on a worker so far, {} null binds so far{p0} -> {verdict}",
            self.what,
            self.frame,
            self.queued,
            self.pending_binds,
            self.null_binds,
        )
    }

    pub fn json(&self, pipe0: Option<u64>) -> String {
        format!(
            "{{\"what\":\"{}\",\"frame\":{},\"queued\":{},\"wanted\":{},\"deferred\":{},\"pending_binds\":{},\"null_binds\":{},\"pipe_0x0\":{},\"complete\":{}}}",
            self.what,
            self.frame,
            self.queued,
            self.wanted.map_or("null".to_owned(), |n| n.to_string()),
            self.deferred.map_or("null".to_owned(), |n| n.to_string()),
            self.pending_binds,
            self.null_binds,
            pipe0.map_or("null".to_owned(), |n| n.to_string()),
            self.complete() && pipe0.unwrap_or(0) == 0
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_last_line_and_judges_completeness() {
        let log = "2026 INFO victory_gpu::settled: pending at capture: frame=900 queued=2727 pending_binds=40 null_binds=5657\n\
                   x\n2026 INFO victory_gpu::settled: pending at capture: frame=1200 queued=0 pending_binds=0 null_binds=12\n";
        let p = PendingAt::parse(log).unwrap();
        assert_eq!((p.frame, p.queued, p.null_binds), (1200, 0, 12));
        assert!(p.line(None).ends_with("picture complete"));
        assert!(p.line(Some(5657)).contains("unbound dispatches, empty compile queue"));
        assert!(p.json(Some(3)).contains("\"complete\":false"));
        assert!(PendingAt::parse("nothing here").is_none());
        assert_eq!((p.wanted, p.deferred), (None, None), "an older child has no split");
    }

    #[test]
    fn the_split_says_what_the_queue_holds() {
        let log = "2026 INFO pending at dump: frame=5593 queued=366 pending_binds=43393 null_binds=15940 wanted=300 deferred=366\n";
        let p = PendingAt::parse(log).unwrap();
        assert_eq!((p.wanted, p.deferred), (Some(300), Some(366)));
        let line = p.line(Some(0));
        assert!(line.contains("366 queued (300 wanted by a bind, 366 deferred ray-tracing/probe tier)"), "{line}");
        assert!(line.ends_with("only deferred-tier work pending)"), "{line}");
        let mixed = PendingAt { deferred: Some(10), ..p };
        assert!(mixed.line(None).ends_with("(work was pending)"));
    }
}

#[cfg(test)]
mod settled_flag_tests {
    use crate::frame_capture::Pick;

    #[test]
    fn capture_settled_sets_its_switch() {
        assert_eq!(Pick::parse("settled").unwrap(), Pick::Settled);
        let env = Pick::Settled.env(std::path::Path::new("/x"));
        assert!(env.contains(&("VICTORY_CAPTURE_SETTLED", "1".to_owned())));
    }
}
