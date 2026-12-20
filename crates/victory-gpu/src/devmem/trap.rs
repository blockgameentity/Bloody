//! The one SIGSEGV trap for title memory we serve from VRAM, shared by its two owners: the
//! executor (`VICTORY_DEVMEM_EXEC=1`, promoted granules) and the pool born in VRAM
//! (`VICTORY_VRAM_POOL`, `phys::vram`). The handler side is `victory_devmem::park::Trap` (a lock-free
//! bucket count of protected granules, the faulting thread parked on a futex); `devmem-svc` threads
//! (`VICTORY_DEVMEM_SVC_THREADS`, default 4, see `svc.rs`) answer every parked fault: the pool first,
//! then the executor.

use std::sync::Once;

use victory_devmem::park::Trap;

use super::host::TRAP;
use super::svc;

/// The trap, made (with its service threads) on first use. `None`: no eventfd/futex on this host.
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
        for i in 0..svc::servers() {
            let name = if i == 0 { "devmem-svc".to_owned() } else { format!("devmem-svc-{i}") };
            if std::thread::Builder::new().name(name).spawn(move || service(i)).is_err() {
                tracing::warn!(server = i, "devmem trap: no service thread");
            }
        }
        svc::watch();
    });
    TRAP.get()
}

fn service(index: usize) {
    svc::enter(index);
    let trap = TRAP.get().expect("trap set before the thread");
    loop {
        trap.serve_once_meta(true, |addr, held, f| {
            let ok = svc::answered(addr, held, f, || match crate::phys::vram::on_fault(addr, held, f) {
                Some(answer) => answer,
                None => super::exec::serve(addr, held) || crate::phys::vram_shadow::went_home_recently(addr),
            });
            (ok, super::critfault::said())
        });
    }
}
