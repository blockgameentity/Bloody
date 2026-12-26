//! No counters on this host: every thread is refused.

use super::events::{Delta, Reading};

pub enum Refused {
    #[expect(dead_code, reason = "only the Linux group asks again")]
    Later,
    Never(String),
}

pub struct Group {
    pub cost: Delta,
}

impl Group {
    pub fn open(_: usize, _: bool) -> Result<Group, Refused> {
        Err(Refused::Never("no perf_event_open on this host".to_owned()))
    }

    pub fn events(&self) -> usize {
        0
    }

    pub fn uses_rdpmc(&self) -> bool {
        false
    }

    pub fn read(&self) -> Option<Reading> {
        None
    }
}

pub fn tsc_hz() -> u64 {
    1
}
