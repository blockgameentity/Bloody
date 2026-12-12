//! The one SIGSEGV trap for title memory we serve from VRAM, shared by its two owners: the
//! executor (`VICTORY_DEVMEM_EXEC=1`, promoted granules) and the pool born in VRAM
//! (`VICTORY_VRAM_POOL`, `phys::vram`). The handler side is `victory_devmem::park::Trap` (a lock-free
//! bucket count of protected granules, the faulting thread parked on a futex); one `devmem-svc`
//! thread answers every parked fault: the pool first, then the executor.

use std::sync::Once;

use victory_devmem::park::Trap;

use super::host::TRAP;

/// The trap, made (with its service thread) on first use. `None`: no eventfd/futex on this host.
pub(crate) fn ensure() -> Option<&'static Trap> {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let Ok(trap) = Trap::new() else {
            tracing::warn!("devmem trap: no eventfd; nothing is placed behind a CPU trap");
            return;
        };
        if TRAP.set(trap).is_err() {
            return;
        }
        // Windows: the vectored handler asks this hook first (Linux: victory-hle registers
        // `devmem_fault` with the loader's signal hook when the books are made).
        #[cfg(windows)]
        victory_windows::devtrap::set(crate::devmem::fault);
        if std::thread::Builder::new().name("devmem-svc".into()).spawn(service).is_err() {
            tracing::warn!("devmem trap: no service thread");
        }
    });
    TRAP.get()
}

fn service() {
    let trap = TRAP.get().expect("trap set before the thread");
    loop {
        trap.serve_once_ctx(true, |addr, held, f| match crate::phys::vram::on_fault(addr, held, f) {
            Some(answer) => answer,
            None => super::exec::serve(addr, held),
        });
    }
}
