//! `VICTORY_TRANSLATE_PHASES=1`: one stderr line per translation phase (ms), for profiling a slow container.

pub(crate) struct Phases {
    name: &'static str,
    last: Option<std::time::Instant>,
}

impl Phases {
    pub(crate) fn new(name: &'static str) -> Self {
        let on = std::env::var_os("VICTORY_TRANSLATE_PHASES").is_some_and(|v| v == "1");
        Phases { name, last: on.then(std::time::Instant::now) }
    }

    pub(crate) fn tick(&mut self, what: &str) {
        if let Some(t) = self.last.as_mut() {
            eprintln!("phase {}::{what} {:.1} ms", self.name, t.elapsed().as_secs_f64() * 1e3);
            *t = std::time::Instant::now();
        }
    }
}
