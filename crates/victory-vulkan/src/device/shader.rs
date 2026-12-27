//! Turning an emitted SPIR-V module into something Vulkan will run.
//!
//! On Vulkan 1.4 (`maintenance5`), `VkShaderModuleCreateInfo` can be chained
//! directly onto `VkPipelineShaderStageCreateInfo::p_next` with a null
//! `VkShaderModule` handle, eliminating `vkCreateShaderModule` /
//! `vkDestroyShaderModule` churn. Pre-1.4 devices fall back to creating a
//! `VkShaderModule` object as before.

use ash::vk;

use super::create::Device;

/// SPIR-V magic number (little-endian word 0 of every valid module).
const SPIRV_MAGIC: u32 = 0x0723_0203;

/// A SPIR-V shader ready for pipeline creation: either inline words (Vulkan
/// 1.4 `maintenance5`) or a `VkShaderModule` destroyed on drop.
pub struct ShaderModule {
    device: crate::device::DeviceTable,
    handle: vk::ShaderModule,
    words: Vec<u32>,
    inline: bool,
    /// The literal-S# specialization (`VICTORY_SAMPLER_STATE=1`), if any.
    spec: Option<Box<Spec>>,
}

/// `VkSpecializationInfo` of a module and what it points at (heap memory the
/// box keeps in place); one `u32` constant per literal S#.
struct Spec {
    entries: Vec<vk::SpecializationMapEntry>,
    data: Vec<u32>,
    literals: Vec<[u32; 4]>,
    info: vk::SpecializationInfo<'static>,
}

// SAFETY: `info` points into this struct's own heap vectors, which are never
// mutated after creation.
unsafe impl Send for Spec {}
// SAFETY: as above, read-only.
unsafe impl Sync for Spec {}

impl Spec {
    /// From the module's sampler names; `None` when it names none.
    fn of(words: &[u32]) -> Option<Box<Spec>> {
        let found = victory_shader::sampler_spec::entries(words);
        if found.is_empty() {
            return None;
        }
        // A heap-form module names *sampler heap slots*, not Set 1 array indices.
        let heap = crate::desc_heap::pipeline::declares_heap(words);
        let values = if heap {
            found.iter().map(|e| (e.spec_id, crate::desc_heap::sampler_slots::slot_of(e.canonical))).collect()
        } else {
            victory_shader::sampler_spec::values(&found)
        };
        let entries = values
            .iter()
            .enumerate()
            .map(|(i, (id, _))| vk::SpecializationMapEntry { constant_id: *id, offset: (i * 4) as u32, size: 4 })
            .collect::<Vec<_>>();
        let data = values.iter().map(|(_, v)| *v).collect::<Vec<_>>();
        // Heap literals were installed by slot_of. Set 1 literals still need their
        // descriptors populated, including on a binary pipeline cache hit.
        let literals = if heap { Vec::new() } else { found.iter().map(|e| e.canonical).collect() };
        let mut spec = Box::new(Spec { entries, data, literals, info: vk::SpecializationInfo::default() });
        spec.info.map_entry_count = spec.entries.len() as u32;
        spec.info.p_map_entries = spec.entries.as_ptr();
        spec.info.data_size = spec.data.len() * 4;
        spec.info.p_data = spec.data.as_ptr().cast();
        Some(spec)
    }
}

impl Device {
    /// Prepares an emitted SPIR-V module for pipeline creation.
    ///
    /// When Vulkan 1.4 `maintenance5` is enabled, stores the validated SPIR-V
    /// words for inline `VkShaderModuleCreateInfo` chaining without creating a
    /// driver `VkShaderModule` handle. Otherwise calls `vkCreateShaderModule`.
    pub fn shader_module(&self, spirv: &[u8]) -> Result<ShaderModule, String> {
        if spirv.is_empty() {
            return Err("an empty SPIR-V module".to_owned());
        }
        if !spirv.len().is_multiple_of(4) {
            return Err(format!(
                "a SPIR-V module must be a whole number of words, not {} bytes",
                spirv.len()
            ));
        }
        let words = words(spirv);
        if self.extensions.maintenance5 {
            if words.first().copied() != Some(SPIRV_MAGIC) {
                return Err(format!(
                    "not a SPIR-V module (magic {:#x}, expected {SPIRV_MAGIC:#x})",
                    words.first().copied().unwrap_or(0)
                ));
            }
            tracing::debug!(
                words = words.len(),
                "shader module prepared inline (Vulkan 1.4 maintenance5)"
            );
            return Ok(ShaderModule {
                device: crate::device::DeviceTable::of(self.device()),
                handle: vk::ShaderModule::null(),
                spec: Spec::of(&words),
                words,
                inline: true,
            });
        }
        let create = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: `words` is a whole number of words, and `self` owns the
        // device it is created on.
        let handle = unsafe { self.device().create_shader_module(&create, None) }.map_err(|e| {
            tracing::error!(words = words.len(), "vkCreateShaderModule failed: {e}");
            format!("vkCreateShaderModule: {e}")
        })?;
        tracing::debug!(words = words.len(), "shader module created");
        Ok(ShaderModule {
            device: crate::device::DeviceTable::of(self.device()),
            handle,
            spec: Spec::of(&words),
            words,
            inline: false,
        })
    }
}

impl ShaderModule {
    /// The handle, for a pipeline's stage (or `vk::ShaderModule::null()` when
    /// using Vulkan 1.4 `maintenance5` inline creation).
    pub fn handle(&self) -> vk::ShaderModule {
        self.handle
    }

    /// The SPIR-V words when using Vulkan 1.4 `maintenance5` inline pipeline
    /// stage creation, or `None` when backed by a `VkShaderModule` handle.
    /// The final SPIR-V words, retained for a stable pipeline-cache key even
    /// when this stage uses a driver shader-module handle.
    pub fn code(&self) -> &[u32] {
        &self.words
    }

    /// Set 1 sampler words recovered from the module, including cached SPIR-V.
    pub fn literal_samplers(&self) -> &[[u32; 4]] {
        self.spec.as_ref().map_or(&[], |s| s.literals.as_slice())
    }

    /// The specialization values (`(constant id, value)`) a stage of this module
    /// carries, empty for a module with none. Part of a pipeline's identity: two
    /// pipelines of one SPIR-V with other values are different pipelines.
    pub fn spec_values(&self) -> Vec<u32> {
        self.spec.as_ref().map_or_else(Vec::new, |s| {
            s.entries.iter().zip(&s.data).flat_map(|(e, v)| [e.constant_id, *v]).collect()
        })
    }

    /// The `VkSpecializationInfo` for the stage using this module.
    pub(crate) fn specialization(&self) -> Option<&vk::SpecializationInfo<'static>> {
        self.spec.as_ref().map(|s| &s.info)
    }

    pub fn inline_code(&self) -> Option<&[u32]> {
        self.inline.then_some(self.words.as_slice())
    }
}

impl Drop for ShaderModule {
    fn drop(&mut self) {
        if self.handle != vk::ShaderModule::null() {
            // SAFETY: created by this object, and we hold the device clone that
            // created it, so the device cannot have been dropped first.
            unsafe { self.device.destroy_shader_module(self.handle, None) };
        }
    }
}

/// The module's bytes as the `u32` words `vkCreateShaderModule` takes.
fn words(spirv: &[u8]) -> Vec<u32> {
    bytemuck::cast_slice(spirv).to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header and one `OpName` naming literal S# `w` as spec constant `id`.
    fn module(names: &[(u32, bool, [u32; 4])]) -> Vec<u32> {
        let mut m = vec![SPIRV_MAGIC, 0x0001_0600, 0, 10, 0];
        for (id, compare, w) in names {
            let text = victory_shader::sampler_spec::name(*id, *compare, *w);
            let mut bytes = text.into_bytes();
            bytes.push(0);
            while bytes.len() % 4 != 0 {
                bytes.push(0);
            }
            let words: Vec<u32> = bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            m.push((words.len() as u32 + 2) << 16 | 5);
            m.push(1);
            m.extend(words);
        }
        m
    }

    #[test]
    fn literal_sampler_names_become_specialization_values() {
        let w = [0x77, 0x88, 0x99, 0xAA];
        let spec = Spec::of(&module(&[(0, false, w), (1, true, [1, 2, 3, 4])])).expect("two entries");
        assert_eq!(spec.entries.len(), 2);
        assert_eq!(spec.literals, [w, [1, 2, 3, 4]]);
        assert_eq!(spec.info.map_entry_count, 2);
        assert_eq!(spec.info.data_size, 8);
        let dense = victory_shader::sampler_state::DENSE_BASE;
        assert!(spec.data[0] >= dense && spec.data[0] < victory_shader::sampler_state::COMPARE_HALF);
        assert!(spec.data[1] >= dense + victory_shader::sampler_state::COMPARE_HALF);
        // The same S# gets the same value in a second module of this process.
        let again = Spec::of(&module(&[(5, false, w)])).unwrap();
        assert_eq!(again.data[0], spec.data[0]);
        assert_eq!(again.entries[0].constant_id, 5);
        assert!(Spec::of(&module(&[])).is_none());
    }
}
