//! A census that can be cut and resumed. `PIXEL_SETTLED=<file>`: programs named there are left out, and every verdict is added.
//! `PIXEL_FOR=<s>`: no program is started after that time. `CONSOLE_PAUSE=<file>`: none while that file exists.

use std::collections::HashSet;
use std::io::Write;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

#[allow(dead_code)] pub(super) struct Settled {
    pub(super) known: HashSet<String>,
    log: Option<Mutex<std::fs::File>>,
    started: Instant,
    limit: Duration,
    pause: Option<String>,
}

#[allow(dead_code)] impl Settled {
    pub(super) fn open() -> Self {
        let at = std::env::var("PIXEL_SETTLED").ok();
        let text = at.as_ref().and_then(|f| std::fs::read_to_string(f).ok()).unwrap_or_default();
        let seconds = std::env::var("PIXEL_FOR").ok().and_then(|v| v.parse().ok()).unwrap_or(u64::from(u32::MAX));
        Self {
            known: text.lines().filter_map(|l| l.split_whitespace().next()).map(str::to_owned).collect(),
            log: at.map(|f| Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(f).expect("the settled file"))),
            started: Instant::now(),
            limit: Duration::from_secs(seconds),
            pause: std::env::var("CONSOLE_PAUSE").ok(),
        }
    }

    /// Whether another program may start.
    pub(super) fn go_on(&self) -> bool {
        self.started.elapsed() <= self.limit && !self.pause.as_ref().is_some_and(|p| std::path::Path::new(p).exists())
    }

    pub(super) fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// Notes a verdict; `line` starts with the hash.
    pub(super) fn add(&self, line: &str) {
        if let Some(log) = &self.log {
            writeln!(log.lock(), "{line}").expect("the settled file");
        }
    }
}
