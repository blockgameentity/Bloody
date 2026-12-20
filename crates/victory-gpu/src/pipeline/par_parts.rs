//! The pre-rasterization and fragment parts of one graphics pipeline, made at the same time.
//!
//! w208 (`target/loop/w208-critpath-waitpatch`, `VICTORY_PIPELINE_STORE=binary`): 2140 store
//! imports in 83 s, 4.15 GiB read, `import_us` 18 ms each; a pipeline whose two shader parts
//! were both missing paid both imports one after the other on one lane worker (`work` p50
//! 49 ms, p90 104 ms), while 20 cores idled. The two parts depend on different shaders and
//! share nothing but the pipeline cache the store replaces, so the second runs on a scoped
//! thread while the first runs here.
//!
//! Only a build that is a store hit does this ([`allow`], set from the warm book, `known_hot`):
//! a cold compile of two big parts at once would stack two compiler IR graphs in RAM, which the
//! lanes' sizes and `big_compile_lock` are there to prevent. `VICTORY_PARALLEL_PARTS=0` = off.

use std::cell::Cell;
use std::sync::OnceLock;

use parking_lot::Mutex;

thread_local! {
    static ALLOWED: Cell<bool> = const { Cell::new(false) };
}

/// Whether the switch is on (`VICTORY_PARALLEL_PARTS=0` = off).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_PARALLEL_PARTS").is_some_and(|v| v == "0"))
}

/// Restores the calling thread's permission when dropped.
pub(super) struct Allow(bool);

impl Drop for Allow {
    fn drop(&mut self) {
        ALLOWED.set(self.0);
    }
}

/// Lets the builds of this thread make their parts at the same time while the guard lives, when
/// `store_hit` (the build is in the warm book) and the switch is on.
pub(super) fn allow(store_hit: bool) -> Allow {
    Allow(ALLOWED.replace(store_hit && enabled()))
}

/// Whether this thread's build may make its parts at the same time.
pub(super) fn allowed() -> bool {
    ALLOWED.get()
}

/// Runs `first` here and `second` on a scoped thread, and answers both. A transient driver
/// refusal `second` noted (`driver_retry`) is noted again on this thread, so the build that
/// asked sees it as it would have after running them one after the other. A panic of `second`
/// continues here; a thread that cannot be started runs `second` here after `first`.
pub(super) fn both<A, B>(first: impl FnOnce() -> A, second: impl FnOnce() -> B + Send) -> (A, B)
where
    B: Send,
{
    let second = Mutex::new(Some(second));
    std::thread::scope(|scope| {
        let spawned = std::thread::Builder::new().name("pipeline-part".into()).spawn_scoped(scope, || {
            let run = second.lock().take()?;
            Some(super::driver_retry::scoped(run))
        });
        let a = first();
        let from_thread = match spawned {
            Ok(handle) => handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
            Err(_) => None,
        };
        let b = match from_thread {
            Some((b, noted)) => {
                super::driver_retry::forward(noted);
                b
            }
            None => (second.lock().take().expect("second ran on no thread"))(),
        };
        (a, b)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn the_two_halves_run_at_the_same_time() {
        let _serial = crate::test_serial::lock();
        // Each waits for the other: a serial run would never get past the first wait.
        let meet = Barrier::new(2);
        let (a, b) = both(
            || {
                meet.wait();
                1
            },
            || {
                meet.wait();
                "two"
            },
        );
        assert_eq!((a, b), (1, "two"));
    }

    #[test]
    fn the_second_half_runs_on_another_thread_and_the_first_here() {
        let _serial = crate::test_serial::lock();
        let here = std::thread::current().id();
        let (a, b) = both(|| std::thread::current().id(), || std::thread::current().id());
        assert_eq!(a, here);
        assert_ne!(b, here);
    }

    #[test]
    fn a_transient_refusal_of_the_second_half_is_seen_by_the_caller() {
        let _serial = crate::test_serial::lock();
        super::super::driver_retry::clear();
        let (_, noted_here) = super::super::driver_retry::scoped(|| {
            both(|| (), || {
                assert!(super::super::driver_retry::note(
                    "vkCreateGraphicsPipelines: An unknown error has occurred, due to an implementation or application bug"
                ));
            })
        });
        assert!(noted_here, "the refusal crossed the thread");
        super::super::driver_gate::reset_for_tests();
        super::super::driver_retry::clear();
    }

    #[test]
    fn no_refusal_on_the_second_half_leaves_the_caller_clean() {
        let _serial = crate::test_serial::lock();
        super::super::driver_retry::clear();
        let (_, noted) = super::super::driver_retry::scoped(|| both(|| (), || ()));
        assert!(!noted);
    }

    #[test]
    #[should_panic(expected = "second half failed")]
    fn a_panic_of_the_second_half_continues_on_the_caller() {
        let _serial = crate::test_serial::lock();
        let _ = both(|| (), || -> () { panic!("second half failed") });
    }

    #[test]
    fn permission_is_scoped_to_the_guard_and_needs_a_store_hit() {
        let _serial = crate::test_serial::lock();
        assert!(!allowed());
        {
            let _no = allow(false);
            assert!(!allowed(), "a cold build stays serial");
        }
        {
            let _yes = allow(true);
            assert_eq!(allowed(), enabled());
            {
                let _inner = allow(false);
                assert!(!allowed());
            }
            assert_eq!(allowed(), enabled(), "the outer permission comes back");
        }
        assert!(!allowed());
    }
}
