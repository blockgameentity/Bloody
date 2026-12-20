//! A compute pipeline's slot, kept by the bind facts (`pipeline::bind_facts`).

/// A compute pipeline's slot in [`super::MADE`], kept by the bind facts of the title pipeline that names it
/// (`pipeline::bind_facts`) so a bind does not take the map's lock and copy the hash again.
#[derive(Clone)]
pub(crate) struct SlotHandle(super::Made);

impl SlotHandle {
    /// What [`super::bind_command`] answers once the pipeline is made (`Some(None)` = refused), or `None` while
    /// it is not: the caller then asks [`super::bind_command`], which starts the compile.
    pub(crate) fn made(&self) -> Option<Option<victory_vulkan::stream::Command>> {
        self.0.cell.get().map(|made| made.as_ref().map(|pipeline| pipeline.bind_command()))
    }
}

/// The slot [`bind_or_prime`] would use for `shader`.
pub(crate) fn slot_handle(shader: &super::Shader) -> SlotHandle {
    SlotHandle(
        super::MADE.get_or_init(|| parking_lot::Mutex::new(std::collections::HashMap::new()))
            .lock()
            .entry(shader.hash().to_string())
            .or_default()
            .clone(),
    )
}

