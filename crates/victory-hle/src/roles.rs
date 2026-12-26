//! The threads this crate starts itself, placed by what they do (`docs/windows-tuning.md`).
//!
//! On Windows `victory_windows::tune::apply_role` sets priority, preferred cores,
//! EcoQoS and MMCSS for the calling thread; on Linux only `Background` can do something
//! (`VICTORY_DSTORAGE_CPUS`, `victory_core::helper_cpus`; Linux places
//! its threads in `victory-loader` / `victory-core::topology`). The title's own
//! threads are made by the title's native `CreateThread` on Windows, so they are
//! placed by `victory-windows`, not here.

/// What a thread of ours does for the title.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// Job and task-queue workers.
    Worker,
    /// DirectStorage readers and decoders.
    Background,
    /// Audio decode and mixing.
    Audio,
}

/// Places the calling thread. The result is kept for the thread's life (it holds
/// the MMCSS registration).
pub(crate) fn apply(role: Role) {
    #[cfg(windows)]
    {
        use victory_windows::tune;
        thread_local! {
            static APPLIED: std::cell::RefCell<Option<tune::role::Applied>> =
                const { std::cell::RefCell::new(None) };
        }
        let applied = tune::apply_role(
            match role {
                Role::Worker => tune::Role::Worker,
                Role::Background => tune::Role::Background,
                Role::Audio => tune::Role::Audio,
            },
            None,
        );
        APPLIED.with_borrow_mut(|slot| *slot = Some(applied));
    }
    // The other roles stay where their maker was (`victory-loader` pins the guest threads).
    #[cfg(not(windows))]
    if role == Role::Background {
        victory_core::helper_cpus::place_dstorage_thread();
    }
}
