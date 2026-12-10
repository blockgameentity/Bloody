//! What a translated shader is consumed as: the module and its bindings.
//!
//! [`Translation`] is what the emitter produces — the SPIR-V module and the
//! binding model the translation discovered. [`HostShader`] is the same thing
//! named the way a *pipeline* wants it, and it lives here rather than in
//! `victory-shader` because it holds the module: `victory-shader` cannot name
//! this crate without a cycle, so the type has to be on this side of that
//! line.
//!
//! The split is not cosmetic. `Translation` is an emitter's answer and may
//! grow a field for any stage of the pipeline; `HostShader` is the cache
//! key's unit and is serialised to disk by `victory-gpu`, so its field list is
//! a *format*: adding one is a cache-invalidating change, and
//! [`HostShader::into_translation`] is how the two stay in step.

use victory_shader::binding::{RootIndexedView, StaticSampler, UserData};
use victory_shader::native::HwStage;

use crate::driver::Translation;

/// A translated shader, as a pipeline binds it.
///
/// Every field is what the pipeline needs and nothing is what only the
/// emitter cared about: the module, the stage, the user-data layout and the
/// descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    /// Which stage this is.
    pub stage: HwStage,
    /// The SPIR-V module, ready for `vkCreateShaderModule`.
    pub spirv: Vec<u8>,
    /// The user-data dwords the shader reads, with the root parameter that
    /// fills each.
    pub user_data: Vec<UserData>,
    /// The immediate samplers, `s<n>` at position `n`, as the console's four
    /// words.
    pub samplers: Vec<[u32; 4]>,
    /// Static samplers the root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads, by root parameter index.
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads.
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader writes.
    pub root_uavs: Vec<u8>,
    /// Table entries indexed by a draw-time constant, so their address is
    /// resolved when the draw is bound rather than when the shader is
    /// translated.
    pub root_indexed_views: Vec<RootIndexedView>,
    /// The vertex attribute locations the module declares, by row: what a
    /// pipeline must describe as vertex inputs for it.
    pub vertex_inputs: Vec<(u32, u8)>,
}

impl HostShader {
    /// The shader as the emitter produced it.
    ///
    /// The static samplers and the indexed views are the root signature's,
    /// not the module's, so they have no `Translation` counterpart and are
    /// dropped here: this is "the module and what it reads", which is what a
    /// re-translation would reproduce.
    pub fn into_translation(self) -> Translation {
        Translation {
            spirv: self.spirv,
            stage: self.stage,
            user_data: self.user_data,
            samplers: self.samplers,
            root_cbvs: self.root_cbvs,
            root_srvs: self.root_srvs,
            vertex_inputs: self.vertex_inputs,
            // Not kept by a host shader: a pipeline that needs them translates.
            vertex_outputs: Vec::new(),
            mesh_pull: Vec::new(),
            machine: false,
        }
    }

    /// The word count of the module, for a log line.
    pub fn words(&self) -> usize {
        self.spirv.len() / 4
    }

    /// Whether the module is empty, which is never a valid translation.
    pub fn is_empty(&self) -> bool {
        self.spirv.is_empty()
    }
}

impl From<Translation> for HostShader {
    /// The emitter's answer with the root signature's own parts left empty:
    /// a caller that has them (`victory-gpu`, from the title's signature)
    /// fills `static_samplers` and `root_indexed_views` in.
    fn from(t: Translation) -> HostShader {
        HostShader {
            stage: t.stage,
            spirv: t.spirv,
            user_data: t.user_data,
            samplers: t.samplers,
            static_samplers: Vec::new(),
            root_cbvs: t.root_cbvs,
            root_srvs: t.root_srvs,
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            vertex_inputs: t.vertex_inputs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            // SPIR-V's magic, little end first, then a version word.
            spirv: 0x0723_0203u32.to_le_bytes().to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: victory_shader::RootType::Table,
                dword: 0,
            }],
            samplers: vec![[1, 2, 3, 4]],
            static_samplers: Vec::new(),
            root_cbvs: vec![0],
            root_srvs: vec![],
            root_uavs: vec![],
            root_indexed_views: vec![],
            vertex_inputs: Vec::new(),
        }
    }

    /// The round trip must not lose what a re-translation would reproduce:
    /// this is the seam between the cache's format and the emitter.
    #[test]
    fn a_translation_round_trips_through_a_host_shader() {
        let shader = one();
        let again: HostShader = HostShader::from(shader.clone().into_translation());
        assert_eq!(again.stage, shader.stage);
        assert_eq!(again.spirv, shader.spirv);
        assert_eq!(again.user_data, shader.user_data);
        assert_eq!(again.samplers, shader.samplers);
        assert_eq!(again.root_cbvs, shader.root_cbvs);
        // The root signature's own parts are the caller's, so they reset.
        assert!(again.static_samplers.is_empty());
        assert!(again.root_indexed_views.is_empty());
    }

    #[test]
    fn an_empty_module_is_not_a_translation() {
        assert!(!one().is_empty());
        assert_eq!(one().words(), 1);
        let empty = HostShader {
            spirv: Vec::new(),
            ..one()
        };
        assert!(empty.is_empty());
        assert_eq!(empty.words(), 0);
    }

    /// A SPIR-V module starts with the magic word, little end first. A cache
    /// entry that does not is not one of ours, which is what the decode in
    /// `victory-gpu` checks first.
    #[test]
    fn the_module_starts_with_the_spir_v_magic() {
        let shader = one();
        let first = u32::from_le_bytes(shader.spirv[..4].try_into().expect("four bytes"));
        assert_eq!(first, 0x0723_0203, "0x07230203 is SPIR-V's magic");
    }
}
