//! Opt-in microsecond CPU/GPU profiling hooks backed by `tracy-client`.
//!
//! Zero-overhead when the `tracy-client/enable` feature is off or no Tracy
//! profiler is attached.

/// Marks the end of a rendered frame in Tracy (no-op when disabled).
#[inline]
pub fn frame_mark() {
    if let Some(client) = tracy_client::Client::running() {
        client.frame_mark();
    }
}

/// Emits a named secondary frame mark (e.g. `"present"`, `"submit"`).
#[inline]
pub fn secondary_frame_mark(name: &'static str) {
    if let Some(client) = tracy_client::Client::running() {
        client.secondary_frame_mark(tracy_client::FrameName::new_leak(name.to_owned()));
    }
}
