//! The pipelines built while a capture is armed, with their SPIR-V: the
//! handle a stream names is only a number, and this is what it was made from.

use std::collections::HashMap;

use parking_lot::Mutex;

/// One shader stage as the frame dump registers it: `(stage, hash, SPIR-V)`.
pub(crate) type Stage = (String, String, crate::spv_intern::Spv);

pub(crate) struct Pipe {
    pub compute: bool,
    pub label: String,
    pub topology: u32,
    pub state: String,
    pub stages: Vec<Stage>,
}

static PIPES: Mutex<Option<HashMap<u64, Pipe>>> = Mutex::new(None);

/// Keeps a graphics pipeline; nothing when no capture is armed.
pub(crate) fn note_graphics(raw: u64, topology: u32, state: &str, stages: &[Stage], label: &str) {
    if !super::armed() {
        return;
    }
    PIPES.lock().get_or_insert_with(HashMap::new).insert(
        raw,
        Pipe { compute: false, label: label.to_owned(), topology, state: state.to_owned(), stages: stages.to_vec() },
    );
}

/// Keeps a compute pipeline.
pub(crate) fn note_compute(raw: u64, hash: &str, spirv: &[u8]) {
    if !super::armed() {
        return;
    }
    PIPES.lock().get_or_insert_with(HashMap::new).insert(
        raw,
        Pipe {
            compute: true,
            label: format!("compute:{hash}"),
            topology: 0,
            state: String::new(),
            stages: vec![("compute".to_owned(), hash.to_owned(), crate::spv_intern::intern(spirv))],
        },
    );
}

/// Runs `f` on the pipeline with this handle.
pub(crate) fn with<T>(raw: u64, f: impl FnOnce(&Pipe) -> T) -> Option<T> {
    PIPES.lock().as_ref()?.get(&raw).map(f)
}
