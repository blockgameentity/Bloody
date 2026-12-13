//! A compile job that panics must still end its slot (b25: a translator panic
//! killed a worker and its binds waited on a pipeline nobody finished).

/// Held by a compile job for its slot: if the job unwinds (a panic in the
/// translator or driver glue) before `cell.set`, `set_refused` fills the slot
/// with a refusal (returns `true` when it did) and the open bind wait is
/// closed, so binds see "refused" instead of "being made" forever.
pub(crate) struct RefuseOnUnwind<F: FnMut() -> bool> {
    pub id: usize,
    pub set_refused: F,
}

impl<F: FnMut() -> bool> Drop for RefuseOnUnwind<F> {
    fn drop(&mut self) {
        if std::thread::panicking() && (self.set_refused)() {
            tracing::warn!(slot = self.id, "a pipeline build panicked: the pipeline is refused");
            super::waits::finished(self.id, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, OnceLock};

    #[test]
    fn a_panicking_build_fills_its_slot_with_a_refusal() {
        let cell: Arc<OnceLock<Option<u8>>> = Arc::new(OnceLock::new());
        let c = Arc::clone(&cell);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _g = RefuseOnUnwind { id: 1, set_refused: || c.set(None).is_ok() };
            panic!("translator");
        }));
        assert!(r.is_err());
        assert_eq!(cell.get(), Some(&None), "binds read a refusal, not 'still being made'");
    }

    #[test]
    fn a_build_that_returns_is_left_alone() {
        let cell: Arc<OnceLock<Option<u8>>> = Arc::new(OnceLock::new());
        {
            let c = Arc::clone(&cell);
            let _g = RefuseOnUnwind { id: 2, set_refused: || c.set(None).is_ok() };
        }
        assert!(cell.get().is_none());
    }
}
