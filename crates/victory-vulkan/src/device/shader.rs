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
    device: ash::Device,
    handle: vk::ShaderModule,
    words: Vec<u32>,
    inline: bool,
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
                device: self.device().clone(),
                handle: vk::ShaderModule::null(),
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
            device: self.device().clone(),
            handle,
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
