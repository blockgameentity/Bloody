//! `interlock.*` for the counters file: primitive-ordered pixel programs and the fragment shader interlock.
//!
//! `interlock.device` is 1 when the device has `fragmentShaderPixelInterlock`; `interlock.ordered` counts
//! POPS programs translated with the interlock in this process, `interlock.unsupported` those made without
//! it (no device feature; `VICTORY_INTERLOCK=0` does not count). Programs served from the SPIR-V cache are
//! not translated in a run: check the log's `interlock` line and the cache folder's `-il` suffix as well.

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("interlock.device".into(), u64::from(victory_shader::interlock::supported())));
    out.push(("interlock.ordered".into(), victory_shader::interlock::ordered()));
    out.push(("interlock.unsupported".into(), victory_shader::interlock::unsupported()));
}

/// States the device's answer to the translator and registers the counters (once, at device creation).
pub(crate) fn init(device_has_it: bool) {
    victory_shader::interlock::set_supported(device_has_it);
    crate::counters::register_provider(fields);
    tracing::info!(
        device = device_has_it,
        switch = victory_shader::interlock::switch_on(),
        "interlock: POPS pixel programs are made {}",
        if victory_shader::interlock::enabled() {
            "with VK_EXT_fragment_shader_interlock (PixelInterlockOrdered)"
        } else {
            "unordered (no fragmentShaderPixelInterlock, or VICTORY_INTERLOCK=0)"
        }
    );
}
