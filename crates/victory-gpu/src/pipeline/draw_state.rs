//! The draw state a title sets on a command list, kept **per list**.
//!
//! D3D12 state belongs to the list: it is set between `Reset` and `Close` and
//! does not carry over to another list. The title records several lists at
//! once from different threads, and a process-wide copy of "the pipeline, the
//! stride, the topology, the pass formats in force" let one list's calls land
//! in another list's pipeline builds and submission-time bind injection --
//! a different picture from run to run.
//!
//! The map is locked only for a field's read or write, never across a pipeline
//! build (which takes the queue's lock) or a list's own lock: callers take a
//! [`snapshot`] and work on that.

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;
use victory_vulkan::stream::Command;

use crate::pipeline::Shader;

/// What one list has set so far.
#[derive(Clone, Default)]
pub(crate) struct Draw {
    /// The graphics bind in force, and the shaders it was made from.
    pub(crate) bind: Option<(Command, Vec<Arc<Shader>>)>,
    /// The topology class `bind` was made for.
    pub(crate) bind_topology: Option<u32>,
    /// `IASetPrimitiveTopology`, as stated.
    pub(crate) topology: Option<u32>,
    /// The vertex stride last stated.
    pub(crate) stride: Option<u32>,
    /// The bound pipeline's input layout: `(format, offset, slot)`.
    pub(crate) elements: Vec<(u32, u32, u32)>,
    /// The bound pipeline's `CB_BLEND0_CONTROL`, when its description named one.
    pub(crate) blend: Option<u32>,
    /// The bound pipeline's depth and stencil words, likewise.
    pub(crate) depth_stencil: Option<[u32; 3]>,
    /// Colour and depth formats of the pass the last `OMSetRenderTargets` named.
    pub(crate) formats: Option<(Vec<i32>, Option<i32>)>,
    /// The vertex and index binds in force.
    pub(crate) vertex: Option<Command>,
    pub(crate) index: Option<Command>,
    /// The state at each pass this list opened, in order (each with no
    /// `opens` of its own).
    pub(crate) opens: Vec<Draw>,
}

/// Records list `this`'s state as a pass opens.
pub(crate) fn note_pass_open(this: crate::object::This) {
    edit(this, |d| {
        let mut at = d.clone();
        at.opens.clear();
        d.opens.push(at);
    });
}

impl Draw {
    /// The topology class a pipeline is built for.
    pub(crate) fn topology_class(&self) -> u32 {
        super::topology::normal(self.topology.unwrap_or(super::topology::DEFAULT))
    }
}

static LISTS: Mutex<Option<HashMap<usize, Draw>>> = Mutex::new(None);

/// Changes list `this`'s state.
pub(crate) fn edit<R>(this: crate::object::This, change: impl FnOnce(&mut Draw) -> R) -> R {
    let mut lists = LISTS.lock();
    change(lists.get_or_insert_with(HashMap::new).entry(this as usize).or_default())
}

/// A copy of list `this`'s state.
pub(crate) fn snapshot(this: crate::object::This) -> Draw {
    LISTS.lock().as_ref().and_then(|m| m.get(&(this as usize)).cloned()).unwrap_or_default()
}

/// A reset (or release) forgets what the list had set.
pub(crate) fn reset(this: crate::object::This) {
    if let Some(m) = LISTS.lock().as_mut() {
        m.remove(&(this as usize));
    }
}
