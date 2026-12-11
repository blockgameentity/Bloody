//! Windows thread roles for the app's own threads (docs/windows-tuning.md).
//!
//! The window's event-loop thread is `Present` (above normal, a P-core, MMCSS "Games"); the title's
//! thread that calls `Present` is the one that records and submits, so it gets `Render` the first
//! time it presents. Each role is held in a thread-local for the thread's life (it owns the MMCSS
//! registration) and logged once as `tune role: ...`. Linux has `nice`/`SCHED_*` elsewhere; there
//! is nothing to do on it.

#[cfg(windows)]
mod imp {
    use victory_windows::tune::role::Applied;
    use victory_windows::tune::{Role, apply_role};

    thread_local! {
        static HELD: std::cell::RefCell<Option<Applied>> = const { std::cell::RefCell::new(None) };
    }

    fn enter(role: Role) {
        HELD.with(|held| {
            if held.borrow().is_none() {
                let applied = apply_role(role, None);
                tracing::info!("{}", applied.status);
                *held.borrow_mut() = Some(applied);
            }
        });
    }

    pub fn render() {
        enter(Role::Render);
    }

    pub fn present() {
        enter(Role::Present);
    }
}

#[cfg(not(windows))]
mod imp {
    pub fn render() {}
    pub fn present() {}
}

/// The calling thread records and submits the title's frames.
pub fn render() {
    imp::render();
}

/// The calling thread owns the window and presents into it.
pub fn present() {
    imp::present();
}
