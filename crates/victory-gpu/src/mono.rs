//! One monotonic clock in ns for the latency counters (`fence.*`, `fence_async.*`, `xqueue.*`):
//! never 0, so 0 can mean "not set".

use std::sync::OnceLock;
use std::time::Instant;

pub(crate) fn ns() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64 + 1
}
