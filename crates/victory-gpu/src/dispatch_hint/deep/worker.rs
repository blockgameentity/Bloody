//! The thread that makes the proofs of [`super::Proof`], the shortest program first: the ray-tracing resolves
//! (~200 of 60 KiB) would otherwise hold up the small kernels the proofs are for.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::Once;

use parking_lot::{Condvar, Mutex};
use victory_shader::native::NativeProgram;

use super::Proof;

type Job = (NativeProgram, &'static Proof);

/// By code length; the proof's address only keeps two programs of one length apart (no order is meant).
static QUEUE: Mutex<BTreeMap<(usize, Reverse<usize>), Job>> = Mutex::new(BTreeMap::new());
static ASKED: Condvar = Condvar::new();

pub(super) fn ask(program: NativeProgram, proof: &'static Proof) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // Without the thread every program stays pending, which is the behaviour without the switch.
        if let Err(e) = std::thread::Builder::new().name("deep-proof".into()).spawn(run) {
            tracing::warn!("VICTORY_PRECISE_DEEP: no thread for the proofs: {e}");
        }
    });
    let mut queue = QUEUE.lock();
    let key = (program.code.len(), Reverse(std::ptr::from_ref(proof) as usize));
    queue.insert(key, (program, proof));
    ASKED.notify_one();
}

fn run() {
    victory_core::topology::pin_background_worker();
    loop {
        let (program, proof) = {
            let mut queue = QUEUE.lock();
            loop {
                if let Some((_, job)) = queue.pop_first() {
                    break job;
                }
                ASKED.wait(&mut queue);
            }
        };
        // A panic of the tracer must not end the thread: the program stays pending, a heap writer.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| proof.settle(&program))).is_err() {
            tracing::warn!("VICTORY_PRECISE_DEEP: the proof of a program panicked");
        }
    }
}
